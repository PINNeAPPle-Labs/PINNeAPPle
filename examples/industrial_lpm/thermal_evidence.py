"""Read-only supplemental thermal diagnostics on already locked LPM cases.

No retraining, model selection, clipping or new solver labels. The passive
furnace maximum-principle check is an engineering screen. The CHT inlet-range
check is only a screening envelope, not a proof of conservation (e.g. pressure
work is not represented by this test).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def _load(path):
    return json.loads(path.read_text())


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(target, prediction, volume=None):
    error = prediction-target
    result = {
        "n_queries": len(target),
        "relative_l2_unweighted": float(np.linalg.norm(error)/max(np.linalg.norm(target), 1e-300)),
        "rmse_k": float(np.sqrt(np.mean(error**2))),
        "mae_k": float(np.mean(np.abs(error))),
        "max_absolute_error_k": float(np.max(np.abs(error))),
    }
    if volume is not None:
        volume = np.asarray(volume)
        if volume.shape != target.shape or not np.isfinite(volume).all() or np.any(volume <= 0):
            raise ValueError("Native cell volumes invalid or misaligned")
        result.update(volume_weighted_relative_l2=float(
            np.sqrt(np.dot(volume, error**2)/np.dot(volume, target**2))),
            volume_weighted_rmse_k=float(np.sqrt(np.average(error**2, weights=volume))))
    return result


def inspect_saved_thermal_run(run: Path):
    """Return auditable thermal diagnostics for exactly the recorded locked labels."""
    root = Path(run).resolve()
    config = _load(root/"configuration.json")
    split = _load(root/"split_audit.json")
    native_index = _load(root/"native_manifest.json")["cases"]
    case_name = config["case"]
    if case_name not in {"exchanger_cht", "furnace_wall"}:
        raise ValueError("Only the native CHT and refractory-wall thermal contracts are supported")
    labels = split["labels"]["locked"]
    if split.get("locked_used_for_selection") is not False or not labels or len(set(labels)) != len(labels):
        raise ValueError("Require recorded distinct independent locked cases")
    cht = case_name == "exchanger_cht"
    case_rows, global_truth, global_prediction = [], [], []
    regions = {region: {"target": [], "prediction": [], "volume": []}
               for region in ("hot", "wall", "cold")} if cht else {}
    margin = 1. if cht else 2.
    for label in labels:
        if not re.fullmatch(r"custom-[0-9]{7}", label):
            raise ValueError("Invalid locked label")
        native_dir = root/"native"/label
        for filename in ("native_fields.npz", "provenance.json"):
            path = native_dir/filename
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Unsafe native artifact path")
            if _hash(path) != native_index[label]["files"][filename]["sha256"]:
                raise ValueError("Native artifact checksum mismatch")
        provenance = _load(native_dir/"provenance.json")
        if provenance["case"] != {
            **provenance["case"],
            "label": label,
            "geometry": native_index[label]["geometry"],
            "operating": native_index[label]["operating"],
            "geometry_id": native_index[label]["geometry_id"],
        }:
            raise ValueError("Native case identity differs from native manifest")
        pred_file = root/"locked_predictions"/(label+".npz")
        if pred_file.is_symlink() or not pred_file.resolve().is_relative_to(root):
            raise ValueError("Unsafe locked prediction path")
        op = provenance["case"]["operating"]
        lo = op["cold_inlet_k" if cht else "cold_bulk_k"]
        hi = op["hot_inlet_k" if cht else "hot_bulk_k"]
        with np.load(pred_file, allow_pickle=False) as fitted, np.load(
                native_dir/"native_fields.npz", allow_pickle=False) as native:
            np.testing.assert_allclose(fitted["query_m"], native["lpm_query_m"], atol=5e-8, rtol=1e-6)
            np.testing.assert_allclose(fitted["target"], native["lpm_temperature_k"], atol=5e-4, rtol=1e-6)
            target, prediction = fitted["target"].ravel(), fitted["prediction"].ravel()
            if (target.shape != prediction.shape or not len(target)
                    or not np.isfinite(target).all() or not np.isfinite(prediction).all()):
                raise ValueError("Non-finite or misaligned locked fields")
            global_truth.append(target)
            global_prediction.append(prediction)
            row = {
                "label": label, "lower_envelope_k": lo, "upper_envelope_k": hi,
                "target_min_k": float(target.min()), "target_max_k": float(target.max()),
                "prediction_min_k": float(prediction.min()), "prediction_max_k": float(prediction.max()),
                "n_queries": len(target),
                "prediction_rows_outside": int(np.count_nonzero((prediction < lo-margin) | (prediction > hi+margin))),
                "native_rows_outside": int(np.count_nonzero((target < lo-margin) | (target > hi+margin))),
                "worst_under_lower_k": float(max(0, lo-prediction.min())),
                "worst_over_upper_k": float(max(0, prediction.max()-hi)),
            }
            if cht:
                if set(native["lpm_query_region"]) != set(regions):
                    raise ValueError("Missing or unexpected native region labels")
                for name, values in regions.items():
                    mask = native["lpm_query_region"] == name
                    np.testing.assert_allclose(native["lpm_query_m"][mask], native[f"{name}_cell_centres_m"])
                    np.testing.assert_allclose(native["lpm_temperature_k"][mask], native[f"{name}_temperature_k"][-1])
                    values["target"].append(target[mask])
                    values["prediction"].append(prediction[mask])
                    values["volume"].append(native[f"{name}_cell_volumes_m3"])
            case_rows.append(row)
    n_outside = sum(r["prediction_rows_outside"] for r in case_rows)
    total = sum(r["n_queries"] for r in case_rows)
    global_metrics = _metrics(np.concatenate(global_truth), np.concatenate(global_prediction))
    regional = {
        name: _metrics(*[np.concatenate(row[k]) for k in ("target", "prediction", "volume")])
        for name, row in regions.items()
    }
    return {
        "case": case_name,
        "locked_used_for_selection": False,
        "screen_scope": (
            "CHT inlet temperature envelope screening only; not a proof of conservation or full energy closure"
            if cht else "Passive homogeneous transient conduction maximum-principle envelope screening"),
        "envelope_margin_k": margin, "n_queries": total,
        "prediction_rows_outside": n_outside, "prediction_fraction_outside": n_outside/total,
        "native_rows_outside": sum(r["native_rows_outside"] for r in case_rows),
        "max_under_lower_k": max(r["worst_under_lower_k"] for r in case_rows),
        "max_over_upper_k": max(r["worst_over_upper_k"] for r in case_rows),
        "screen_passed": n_outside == 0,
        "global_metrics": global_metrics, "regional_metrics": regional,
        "locked_cases": case_rows,
        "qualification": "Supplement only; no VeriPhysics upgrade, no model refit, no experimental or production claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Optional new output file; stdout when omitted")
    args = parser.parse_args()
    text = json.dumps(inspect_saved_thermal_run(args.run), indent=2, allow_nan=False)+"\n"
    if args.out:
        with args.out.open("x") as dest:
            dest.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
