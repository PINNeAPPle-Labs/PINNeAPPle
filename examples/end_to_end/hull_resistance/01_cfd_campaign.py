"""Stage 1 of the hull study: the validation cases and the design of experiments, in OpenFOAM.

Two things happen here, and they are separate on purpose:

* **the validation case** -- the Wigley hull of the family at one Froude number, on three meshes, which is the only
  geometry of this family with eighty years of towing-tank literature behind it. It leaves a VeriPhysics parecer
  (:mod:`pinneapple_autolab.domains.ship_verdict`) with the grid-convergence check and the ITTC-57 comparison.
* **the design of experiments** -- maximin points over L/B, B/T, Cb and Fr inside the design space, each one a case
  of :class:`~pinneapple_autolab.domains.ship.ShipHull`, resumable: a case that already has its record is not run
  again, so the campaign survives being stopped.

    python examples/end_to_end/hull_resistance/01_cfd_campaign.py              # validation + 12 DOE cases
    HULL_DOE=24 python examples/end_to_end/hull_resistance/01_cfd_campaign.py # a larger campaign
    HULL_RUNS=/big/disk/hull python ... 01_cfd_campaign.py                    # keep the runs off the repository

Each run is about ten minutes on eight cores of an Apple-silicon laptop (about 100 000 cells, interFoam, 10 s of
physical time = 2.7 hull lengths of travel).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from pinneapple_autolab.domains.ship import BASELINE, VARIABLES, ShipHull  # noqa: E402
from pinneapple_autolab.domains.ship_verdict import parecer_of_run  # noqa: E402
from pinneapple_autolab.study.campaign import (  # noqa: E402
    load_records,
    plan_doe,
    run_campaign,
    space_from_variables,  # noqa: E402
)
from pinneapple_simulation.naval.hull_form import HullForm  # noqa: E402
from pinneapple_simulation.naval.ship_resistance import ShipResistance, qa_checks  # noqa: E402

RUNS = os.environ.get("HULL_RUNS", os.path.join(HERE, "runs"))
RES = os.path.join(HERE, "results")
N_DOE = int(os.environ.get("HULL_DOE", "12"))
PROCS = int(os.environ.get("HULL_PROCS", "8"))
MESHES = ("L0", "L1", "L2")


def validation(runs: str) -> dict:
    """The Wigley model on the three meshes, then the parecer of the campaign mesh against the finest."""
    out = {}
    wigley = HullForm()                                    # L 3 m, B 0.3 m, T 0.1875 m, Cb 4/9, Fr 0.30
    speed = wigley.speed_for_froude(0.30)
    for mesh in MESHES:
        sim = ShipResistance(hull=wigley, speed=speed, mesh=mesh, procs=PROCS, end_time=10.0,
                             sample_every=0.5)
        meta = sim.run(os.path.join(runs, "validation", f"wigley_{mesh}"), procs=PROCS)
        out[mesh] = {"meta": {k: v for k, v in meta.items()
                              if k not in ("history", "hull_cp", "hull_cf", "wave", "hull_points", "hull_regions",
                                           "wave_x", "wave_y")},
                     "qa": qa_checks(meta), "params": {"L_B": 10.0, "B_T": 1.6, "cb": 4.0 / 9.0, "Fr": 0.30}}
        print(f"[validation] {mesh}: " + ("ok" if meta.get("ok") else f"FAILED {meta.get('error')}"),
              f"Ct={meta.get('Ct')} Cf={meta.get('Cf')} cells={meta.get('cells')}", flush=True)
    l1, l2 = out["L1"]["meta"], out["L2"]["meta"]
    if l1.get("Ct") and l2.get("Ct"):
        gci = {"gci_pct": abs(l1["Ct"] - l2["Ct"]) / abs(l2["Ct"]) * 100.0, "limit_pct": 5.0,
               "ok": abs(l1["Ct"] - l2["Ct"]) / abs(l2["Ct"]) * 100.0 <= 5.0, "finer": "L2",
               "note": "two meshes: a difference, not a three-mesh Roache GCI with an observed order"}
        out["L1"]["meta"]["gci"] = gci
        p = parecer_of_run({"L_B": 10.0, "B_T": 1.6, "cb": 4.0 / 9.0, "Fr": 0.30}, l1,
                           finer={"mesh": "L2", "Ct": l2["Ct"]},
                           out_html=os.path.join(runs, "validation", "veriphysics.html"))
        out["parecer"] = {k: p[k] for k in ("status", "reason", "failures", "warnings", "not_run", "case_id",
                                            "dossier")}
        print(f"[validation] parecer: {p['status']} -- {p['reason']}", flush=True)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "validation.json"), "w"), indent=1, default=str)
    return out


def doe(runs: str, n: int) -> list:
    """The maximin design of experiments, run through the study's campaign (resumable)."""
    cases = plan_doe(space_from_variables(VARIABLES), n=n, method="maximin", seed=0)
    sim = ShipHull(mesh="campaign", procs=PROCS, end_time=8.0)
    base = sim.check(BASELINE)
    if base:
        raise SystemExit(f"the baseline does not pass its own checks: {base}")
    recs = run_campaign(sim, cases, runs, purpose="doe", reason="maximin over the design space")
    ok = [r for r in recs if r.ok]
    print(f"[doe] {len(ok)}/{len(recs)} cases solved", flush=True)
    for r in ok[:40]:
        print(f"   {r.id}: Ct={r.outputs.get('Ct'):.5f} Fr={r.params['Fr']:.3f} Cb={r.params['cb']:.3f} "
              f"[{r.cost_s:.0f} s]", flush=True)
    return recs


def main() -> int:
    os.makedirs(runs_dir := RUNS, exist_ok=True)
    if os.environ.get("HULL_SKIP_VALIDATION") != "1":
        validation(runs_dir)
    doe(runs_dir, N_DOE)
    records = load_records(runs_dir)
    print(f"[campaign] {sum(1 for r in records if r.ok)} runs recorded in {runs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
