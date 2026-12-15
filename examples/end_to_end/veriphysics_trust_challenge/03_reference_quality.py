"""Stage 3: how good the reference itself is, and where the checks' thresholds come from.

    python examples/end_to_end/veriphysics_trust_challenge/03_reference_quality.py

Three measurements, none of which involves a surrogate:

* **reproducibility** -- the same designs, solved by the committed campaign on a different machine, against the runs
  this example made here: the drag, the skin pressure and the cost. A reference nobody can reproduce is not a
  reference, and the size of *its* spread is the floor under every comparison that follows.
* **the reference's own physics** -- mass balance, continuity residual and momentum residual of the *solver's* field
  on the sampling lattice. This is the level the lattice itself leaves unbalanced, and a prediction cannot be held to
  a stricter one.
* **the threshold file** -- the declared tolerance for each check beside the measured reference level, and the
  effective threshold (``max(declared, 2 x reference p95)``) the checks then use. Written to
  ``results/tolerances.json`` and frozen before any model is judged.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

import numpy as np  # noqa: E402
from vp_trust import campaign, checks, config, volume  # noqa: E402

COMMITTED = os.path.join(ROOT, "examples", "end_to_end", "ahmed_body", "results", "cfd_runs")


def committed_records() -> dict[str, dict]:
    from pinneapple_autolab.ledger import RunRecord

    d = os.path.join(COMMITTED, "results")
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as fh:
                r = RunRecord(**json.load(fh))
            out[r.id] = {"params": r.params, "outputs": r.outputs, "meta": r.meta,
                         "fields": os.path.join(COMMITTED, "fields", f"{r.id}.npz")}
    return out


def main() -> int:
    lat = volume.lattice()
    local = campaign.load_cases()
    remote = committed_records()
    pairs = []
    for rid, case in sorted(local.items()):
        target = rid if rid in remote else ("val_25.0" if rid == "baseline" else None)
        if target is None or target not in remote:
            continue
        ref = remote[target]
        cp_local = np.asarray(case["template_cp"], float)
        rel_cp = None
        if os.path.exists(ref["fields"]):
            with np.load(ref["fields"]) as d:
                cp_remote = np.asarray(d["cp"], float)
            if cp_remote.shape == cp_local.shape:
                rel_cp = float(np.linalg.norm(cp_local - cp_remote) / np.linalg.norm(cp_remote))
        cd_l, cd_r = float(case["outputs"]["CD"]), float(ref["outputs"]["CD"])
        pairs.append({"id": rid, "remote_id": target, "params": case["params"],
                      "CD_local": cd_l, "CD_remote": cd_r, "CD_rel": abs(cd_l - cd_r) / abs(cd_r),
                      "CL_local": float(case["outputs"].get("CL", np.nan)),
                      "CL_remote": float(ref["outputs"].get("CL", np.nan)),
                      "cp_rel_l2": rel_cp,
                      "cells_local": int(case["meta"].get("cells", 0) or 0),
                      "cells_remote": int(ref["meta"].get("cells", 0) or 0),
                      "cost_local_s": float(case["meta"].get("timings_s", {}).get("total", np.nan))})
    cd = np.array([p["CD_rel"] for p in pairs]) if pairs else np.zeros(1)
    cps = np.array([p["cp_rel_l2"] for p in pairs if p["cp_rel_l2"] is not None]) if pairs else np.zeros(1)

    # ---- the reference's own residuals on the lattice
    per_case, ref_level = {}, {}
    for rid, case in sorted(local.items()):
        U = np.asarray(case["U"], float)
        p = np.asarray(case["p"], float)
        inside = np.asarray(case["inside"], bool)
        mb = checks.mass_balance(lat, U)
        co = checks.continuity_residual(lat, U, inside)
        mo = checks.momentum_residual(lat, U, p, inside)
        per_case[rid] = {"mass": mb["relative"], "continuity": co["relative"], "momentum": mo["relative"],
                         "cells": int(case["meta"].get("cells", 0) or 0),
                         "yplus_mean": (case["meta"].get("yplus") or {}).get("mean"),
                         "mass_balance_solver": (case["meta"].get("mass_balance") or {}).get("net_m3_s"),
                         "convergence": case["meta"].get("convergence")}
    for key, name in (("mass", "mass_conservation"), ("continuity", "continuity_residual"),
                      ("momentum", "momentum_residual")):
        vals = np.array([v[key] for v in per_case.values() if np.isfinite(v[key])])
        ref_level[name] = {"p50": float(np.median(vals)) if len(vals) else None,
                           "p95": float(np.quantile(vals, 0.95)) if len(vals) else None,
                           "max": float(np.max(vals)) if len(vals) else None}

    # ---- the reference against the wind tunnel: Ahmed, Ramm & Faltin (1984), the six slant angles, 60 m/s
    from pinneapple_autolab.domains.ahmed import AHMED_1984_CD, AHMED_1984_SOURCE

    tunnel = []
    for slant, measured in AHMED_1984_CD.items():
        rid = f"val_{slant:04.1f}"
        if rid in remote:
            cfd = float(remote[rid]["outputs"]["CD"])
            tunnel.append({"slant_deg": slant, "CD_tunnel": measured, "CD_cfd": cfd,
                           "relative": abs(cfd - measured) / measured, "source": AHMED_1984_SOURCE})
    tunnel_rel = np.array([t["relative"] for t in tunnel]) if tunnel else np.zeros(1)

    declared = {k: float(v["tolerance"]) for k, v in config.acceptance().items()}
    effective = dict(declared)
    for name in ("mass_conservation", "continuity_residual", "momentum_residual"):
        lvl = ref_level[name]["p95"]
        if lvl is not None:
            effective[name] = float(max(declared[name], 2.0 * lvl))
    tol = {"declared": declared, "reference_level": ref_level, "effective": effective,
           "rule": "effective = max(declared, 2 x p95 of the reference field's own value), calibrated on the "
                   "solver's fields before any surrogate is judged",
           "per_case": per_case}

    out = {"pairs": pairs,
           "wind_tunnel": tunnel,
           "wind_tunnel_summary": {"n": len(tunnel), "cd_rel_median": float(np.median(tunnel_rel)),
                                   "cd_rel_max": float(np.max(tunnel_rel))} if tunnel else {},
           "summary": {"n": len(pairs), "cd_rel_median": float(np.median(cd)), "cd_rel_p95": float(np.quantile(cd, 0.95)),
                       "cd_rel_max": float(np.max(cd)), "cp_rel_l2_median": float(np.median(cps)),
                       "cp_rel_l2_max": float(np.max(cps))},
           "environment_local": _env(os.path.join(config.RUNS, "environment.json")),
           "environment_remote": _env(os.path.join(COMMITTED, "environment.json")),
           "note": "the local runs use 600 iterations and the committed ones 800 (see configs/challenge.json); the "
                   "difference between the two averaging windows is part of the spread measured here"}
    os.makedirs(config.RESULTS, exist_ok=True)
    for name, payload in (("reproducibility.json", out), ("tolerances.json", tol)):
        with open(os.path.join(config.RESULTS, name), "w") as f:
            json.dump(payload, f, indent=1, default=float)
    print(f"paired designs {len(pairs)}: CD rel. difference median {np.median(cd):.3%}, p95 {np.quantile(cd, 0.95):.3%}")
    print("reference residual p95:", {k: round(v['p95'], 4) for k, v in ref_level.items() if v['p95'] is not None})
    print("effective tolerances:", {k: round(v, 4) for k, v in effective.items()})
    return 0


def _env(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        d = json.load(f)
    return {k: d.get(k) for k in ("platform", "machine", "cpu_count", "cpu", "python", "git_commit", "numpy")}


if __name__ == "__main__":
    raise SystemExit(main())
