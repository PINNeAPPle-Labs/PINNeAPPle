"""The #562 acceptance run: a Transolver trained on AhmedML surfaces, and the Cd error it reports against a published number.

The pipeline under test is :mod:`pinneapple_neural.case_surrogate`: a folder of cases -> a dataset (surface + volume)
-> a Transolver (or the reference operator framework's DoMINO) -> the surface field and the Cd/Cl integrated from it -> a report. What this
case adds is the only thing a pipeline cannot supply: an outside dataset and an outside number.

The dataset
-----------
AhmedML (Ashton, Maddix, Gundry & Shabestari, arXiv:2407.20801) is 500 parametric Ahmed bodies run in OpenFOAM v2212
with hybrid RANS-LES, published on the Hugging Face Hub under CC BY-SA 4.0 (2 TB; the surface file of a case is
82 MB, its force file 66 KB). The pipeline reads ``run_<i>/boundary_<i>.vtp`` for the pressure coefficient, its own
published quadrature (``boundary_cell_area_<i>.npy``), ``force_mom_<i>.csv`` for the drag the dataset reports and
``geo_parameters_<i>.csv`` for the design point.

Nothing here downloads it. ``--root`` is where it already is; bring the cases you want with
:func:`pinneapple_data.ashton.loader.fetch` -- ``fetch("surface", i, root=...)`` and ``fetch("forces", i, root=...)``,
or ``fetch("areas", i, root=...)`` for the published quadrature -- or take the dataset from its card.

The published number
--------------------
Two comparisons, and they are not the same claim:

* **per case**, the Cd the model integrates from its own predicted surface field against the Cd that case publishes.
  This is the sharp one: same body, same reference area (0.112 m^2, held constant across the variants in
  ``force_mom_i.csv``), and the truth is a solved number for exactly that geometry.
* **at design-space level**, the predicted mean Cd beside the paper's own drag for the reference Ahmed body at a 25
  degree slant: Cd 0.285 for the dataset's fine-mesh hybrid RANS-LES and 0.299 for the experiment (Meile et al.), both
  quoted from ``pinneapple_data.ashton.benchmark.BASELINES``. The 500 variants range around that body, so this is
  context, not an accuracy statement, and the report prints it as such.

    python -m benchmarks.ahmedml_cd --root ~/data/ashton/ahmedml --limit 40 --epochs 30
    python -m benchmarks.ahmedml_cd --root ~/data/ashton/ahmedml --limit 40 --epochs 30 --family domino --steps 200

Nothing in this file is run by the test suite: the tests prove the pipeline on case folders they write themselves, and
no AhmedML number is claimed anywhere in CI. That is deliberate -- a benchmark that runs on a fixture reports a number
about the fixture.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

OUT = "benchmarks/_out/ahmedml_cd"

#: What one run costs and what it measures. The defaults are a laptop bench: 40 of the 500 bodies, a 1024-face
#: subsample of each 1.1-million-face surface, and thirty epochs of a small Transolver.
PROTOCOL = {
    "limit": 40,
    "surface_points": 1024,
    "volume_points": 0,
    "epochs": 30,
    "batch": 4,
    "lr": 2e-3,
    "hidden": 96,
    "depth": 4,
    "slices": 16,
    "heads": 8,
    "n_points": 1024,
    "test_fraction": 0.25,
    "seed": 0,
    "family": "transolver",
}


def _paths(root: str | Path) -> Path:
    return Path(root).expanduser()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/ashton/ahmedml", help="where AhmedML is on disk (nothing is downloaded)")
    ap.add_argument("--limit", type=int, default=PROTOCOL["limit"], help="how many cases to read")
    ap.add_argument("--epochs", type=int, default=PROTOCOL["epochs"])
    ap.add_argument("--points", type=int, default=PROTOCOL["surface_points"], help="faces kept per case")
    ap.add_argument("--volume-points", type=int, default=PROTOCOL["volume_points"],
                    help="interior points sampled per case (needs volume_<i>.vtu, 5.6 GB per case)")
    ap.add_argument("--family", default=PROTOCOL["family"], choices=("transolver", "pointnet", "domino"))
    ap.add_argument("--steps", type=int, default=200, help="DoMINO's budget, in steps (family=domino)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    from pinneapple_neural.case_surrogate import run

    root = _paths(args.root)
    if not root.is_dir():
        print(f"{root} is not there. AhmedML is CC-BY-SA 4.0 and 2 TB, so this run does not fetch it: bring the cases "
              "with pinneapple_data.ashton.loader.fetch('surface', i, root=...) (82 MB each) or from the dataset card.",
              file=sys.stderr)
        return 2
    report = run(root, Path(args.out), family=args.family, test_fraction=PROTOCOL["test_fraction"],
                 open_kwargs={"dataset": "ahmedml", "limit": args.limit, "surface_points": args.points,
                              "volume_points": args.volume_points},
                 epochs=args.epochs, batch=PROTOCOL["batch"], lr=PROTOCOL["lr"], hidden=PROTOCOL["hidden"],
                 depth=PROTOCOL["depth"], slices=PROTOCOL["slices"], heads=PROTOCOL["heads"],
                 n_points=args.points, steps=args.steps, seed=PROTOCOL["seed"])
    report["protocol"] = {**PROTOCOL, "limit": args.limit, "epochs": args.epochs, "surface_points": args.points,
                          "family": args.family, "root": str(root)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    summary = report["evaluation"]["summary"]
    print(f"{summary['cases']} held-out Ahmed bodies, {report['model']['fit']['budget'].get('parameters')} parameters")
    print(f"  surface field: relative L2 {summary['relative_l2_mean']:.4f} (worst {summary['relative_l2_worst']:.4f})")
    print(f"  Cd: {summary['cd_absolute_error_mean']:.4f} absolute, {100 * summary['cd_relative_error_mean']:.2f} % "
          f"relative (worst {summary['cd_absolute_error_worst']:.4f})")
    print(f"  Cd mean: predicted {summary['cd_predicted_mean']:.4f}, reported {summary['cd_truth_mean']:.4f}")
    print(f"report: {os.path.join(args.out, 'report.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
