"""Evaluate selected, already trained scalar model using untouched test/shift data.

No model selection or fit. Scalar QoIs do not support field PDE/boundary or
conservation verification. Use only the self-produced, trusted model pickle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pinneapple_analysis.surrogate.model import SurrogateModel
from pinneapple_veriphysics.surrogate_gates import (
    SurrogateGateReport,
    SurrogateGateResult,
    run_surrogate_gates,
)


class _Bundle:
    def __init__(self, values):
        self.values = values
        self.manifest = SimpleNamespace(id="native-civil-water-pipe-qoi")

    def field_array(self, name):
        return self.values[name]


def evaluate(folder: Path) -> dict:
    data = np.load(folder / "dataset.npz", allow_pickle=False)
    model = SurrogateModel.load(folder / "model")
    report = SurrogateGateReport(model=model.card["method"], field="scalar QoIs")
    forecast = {}
    for part in ("test", "shift"):
        idx = data[part]
        pred = model.predict_array(data["X"][idx])
        truth = data["Y"][idx]
        names = data["output_names"].tolist()
        p = _Bundle(dict(zip(names, pred.T, strict=True)))
        t = _Bundle(dict(zip(names, truth.T, strict=True)))
        forecast[part] = {"indices": idx.tolist(), "predicted": pred.tolist(), "reference": truth.tolist()}
        for name in names:
            # Existing VeriPhysics default threshold, fixed before reading locked results.
            result = run_surrogate_gates(p, reference=t, field=name, model=report.model,
                                         gates=("accuracy",), tolerance=0.05).results[0]
            result.check_id = f"{part}.{name}.accuracy"
            report.results.append(result)
        report.results.append(SurrogateGateResult(f"{part}.finite_positive_qoi",
                                                 bool(np.isfinite(pred).all() and (pred > 0).all())))
    for gate in ("field_conservation", "field_boundary", "field_pde_residual", "experimental_validation",
                 "calibrated_grouped_uncertainty"):
        report.results.append(SurrogateGateResult(gate, None, detail="not measured for this scalar research model"))
    decision = "REJECT" if report.failed else "REVIEW"
    return {**report.to_dict(), "decision": decision, "qualification": "not_qualified",
            "deployment_authorized": False, "predictions": forecast}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.folder)
    (args.folder / "veriphysics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
