"""The FastPhysics pipeline, end to end, as one page: geometry -> reference CFD -> screening case -> design of
experiments -> the verification parecer -> the 3-D view -> what is left to do.

This is the run behind the Studio dashboard. It does **not** start a solver: it reads the reference case that is on
disk, writes (but does not run) the screening case, plans the DOE the surrogate will be trained on, and renders the
status the evidence supports. Running the cases is the next step, and the page says so in terms someone can act on --
which case, how long, on how many cores.

    HULL_RUN=~/Documents/GitHub/pin-runs/wigley-long \
    HULL_OUT=~/Documents/GitHub/pin-runs/hull-studio \
    python examples/end_to_end/hull_resistance/02_studio_pipeline.py

Environment: ``HULL_RUN`` (a finished interFoam case; default ``~/Documents/GitHub/pin-runs/wigley-long``),
``HULL_OUT`` (where the dashboard goes), ``HULL_DOE`` (how many screening points to plan, default 12),
``HULL_FR`` (default 0.27, the Froude number of the reference run).

Exit code 0 when the verification layer supports the result, 1 when it does not -- the page is written either way,
because a failed parecer is a result.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pinneapple_autolab.domains.ship_report import plan_screening_doe, render_dashboard  # noqa: E402
from pinneapple_autolab.domains.ship_verdict import parecer_of_run  # noqa: E402
from pinneapple_simulation.naval.hull_form import HullForm  # noqa: E402
from pinneapple_simulation.naval.ship_double_body import ShipDoubleBody  # noqa: E402
from pinneapple_simulation.naval.ship_resistance import ShipResistance  # noqa: E402

HOME = Path.home()
DEFAULT_RUN = HOME / "Documents" / "GitHub" / "pin-runs" / "wigley-long"
DEFAULT_OUT = HOME / "Documents" / "GitHub" / "pin-runs" / "hull-studio"
STEPS: list[dict] = []


class _Step:
    """Time a stage of the pipeline and keep it for the page ('steps that ran')."""

    def __init__(self, name: str, text: str):
        self.row: dict = {"name": name, "text": text}
        print(f"[{len(STEPS) + 1}] {name}: {text}", flush=True)

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self.row

    def __exit__(self, exc_type, exc, tb):
        self.row.update(seconds=round(time.perf_counter() - self.t0, 1), ok=exc is None)
        STEPS.append(self.row)
        if exc is not None:
            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
        return False


def main() -> int:
    run = Path(os.environ.get("HULL_RUN", str(DEFAULT_RUN))).expanduser()
    out = Path(os.environ.get("HULL_OUT", str(DEFAULT_OUT))).expanduser()
    n_doe = int(os.environ.get("HULL_DOE", "12"))
    fr = float(os.environ.get("HULL_FR", "0.27"))
    if not run.is_dir():
        print(f"the reference case {run} is not there; set HULL_RUN to a finished interFoam case", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    hull = HullForm()                                  # the Wigley corner: the case with published numbers
    speed = hull.speed_for_froude(fr)

    with _Step("geometry", "the parametric hull family: the Wigley corner, closed and hydrostatically consistent"):
        warnings = hull.check()

    with _Step("reference CFD", f"read back {run.name}: every written time of interFoam (VOF free surface)"):
        ref = ShipResistance(hull=hull, speed=speed, mesh="campaign")._read_all(str(run))

    with _Step("screening case", "write (not run) the double-body case: steady RANS, hull mirrored at the waterline"):
        db = ShipDoubleBody(hull, speed=speed, mesh="L1")
        db_info = db.flow().write(str(out / "double-body-case"), 8)
        db_info["ref_area"] = 2.0 * hull.wetted_area
        db_check = db.check()

    with _Step("design of experiments", f"plan {n_doe} screening points over the family (maximin, no runs)"):
        doe = plan_screening_doe(n_doe)

    with _Step("verification", "the parecer the reference run supports, with its dossier on disk"):
        meta = dict(ref)
        meta.update(speed=speed, mesh="campaign", procs=8, end_time=float(ref.get("t_last", 0.0)),
                    cases=str(run), hull=hull.__dict__)
        params = {"L_B": hull.L_B, "B_T": hull.B_T, "cb": hull.cb, "Fr": fr}
        parecer = parecer_of_run(params, meta, actor="hull studio", out_html=str(out / "veriphysics.html"))

    with _Step("page", "figures, the 3-D scene and the dashboard"):
        page = render_dashboard(hull, speed, ref, out_dir=str(out), parecer=parecer, doe=doe, db_info=db_info,
                                db_check=db_check, steps=STEPS, run_name=run.name, warnings=warnings)

    with open(out / "pipeline.json", "w") as f:
        json.dump({"steps": STEPS, "screening": db_info, "doe": doe, "page": page["page"],
                   "status": parecer["status"], "reason": parecer.get("reason", ""),
                   "dossier": parecer.get("dossier", ""),
                   "reference": {k: v for k, v in ref.items() if isinstance(v, (int, float, str))}}, f, indent=1)
    print(f"\ndashboard: {page['page']}\n3-D view:  {page['three_d']}\ndossier:   {parecer.get('dossier')}")
    return 0 if parecer["status"] in ("validated", "review required") else 1


if __name__ == "__main__":
    raise SystemExit(main())
