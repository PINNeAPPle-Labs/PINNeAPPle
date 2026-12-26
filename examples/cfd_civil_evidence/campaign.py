"""Small native CFD → scalar-surrogate research demonstration, not an LPM/field qualification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_analysis.cost.equal_budget import ComputeBudget
from pinneapple_simulation.pipelines.freecad_openfoam import Sweep, fit_surrogate
from pinneapple_simulation.pipelines.freecad_openfoam.studies import heated_pipe
from pinneapple_simulation.pipelines.freecad_openfoam.sweep import predict_screened

# Fixed before any native study is run. Distinct geometric sizes and heated
# length/diameter ratios, hydrodynamic entry model in original reference range.
DESIGN = [
    {"D": 8.0 + .4 * i, "L_entry": 6 * (8.0 + .4 * i),
     "L_heated": (8.0 + .4 * i) * (8.5 + .5 * ((i * 5) % 8)),
     "Re": 80.0 + 5.0 * ((i * 3) % 5), "Pr": 1.8 + .1 * ((i * 2) % 5)}
    for i in range(12)
]
INPUTS = ["D", "L_entry", "L_heated", "Re", "Pr"]
OUTPUTS = ["dp_total_pa", "Nu_m"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--fit-existing", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    spec = heated_pipe(12, backend="fake", procs=1)
    sweep = Sweep(spec, DESIGN, folder)
    rows = sweep.table() if args.fit_existing else sweep.run(parallel=args.parallel)
    accepted = [r for r in rows if r["state"] == "passed"]
    admission = {"requested": len(DESIGN), "states": {r["id"]: r["state"] for r in rows},
                 "accepted": len(accepted), "scope": "medium-mesh research only; no per-design mesh convergence",
                 "source": "OpenFOAM v1912 native simpleFoam + scalarTransportFoam; procedural CAD"}
    (folder / "admission.json").write_text(json.dumps(admission, indent=2) + "\n")
    if len({r["geometry_group"] for r in accepted}) < 8:
        print(json.dumps(admission, indent=2))
        raise SystemExit("insufficient independent accepted geometry groups; no model fit")
    fit = fit_surrogate(rows, INPUTS, OUTPUTS, methods=["ridge", "mlp"],
                        budget=ComputeBudget(steps=80, wall_s=10), seed=1729)
    if fit.model is None:
        raise SystemExit("all candidates failed; no model fit")
    fit.model.save(folder / "model")
    data, sp = fit.data, fit.splits
    np.savez_compressed(folder / "dataset.npz", X=data.X, Y=data.Y,
                        groups=data.groups.astype(str), input_names=np.array(INPUTS), output_names=np.array(OUTPUTS),
                        train=sp.train, val=sp.val, test=sp.test, shift=sp.shift,
                        case_sha256=np.array(data.meta["case_sha256"]))
    ood = predict_screened(fit, {"D": 100, "L_entry": 600, "L_heated": 1000, "Re": 100, "Pr": 2})
    chosen = {"admission": admission, "selection": fit.best, "splits": sp.to_dict(),
              "validation_ranking": fit.ranking("val"), "selected_metrics": fit.model.card["metrics"],
              "train_only_mean_baseline": fit.limitations["train_only_mean_baseline"],
              "trust": fit.trust, "OOD_probe": ood, "qualification": "not_qualified",
              "deployment_authorized": False}
    (folder / "selected_report.json").write_text(json.dumps(chosen, indent=2) + "\n")
    (folder / "study.json").write_text(json.dumps(fit.to_dict(), indent=2) + "\n")
    (folder / "study.md").write_text(fit.to_markdown())
    print(json.dumps(chosen, indent=2), flush=True)


if __name__ == "__main__":
    main()
