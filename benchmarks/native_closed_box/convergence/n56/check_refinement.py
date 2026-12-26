"""Verify the novel mesh against the unchanged civilian cavity protocol and scorer."""

import argparse
import csv
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def adjacent_pair(coarse, fine, prediction_coarse, prediction_fine):
    """Use the exact published comparator support and relative L2 convention."""
    q, qb = coarse["coordinates"], fine["coordinates"]
    axes = (qb[:, 0, 0, 0], qb[0, :, 0, 1], qb[0, 0, :, 2])
    values, references = [], []
    for t in (4, 8, 12):
        ai = np.flatnonzero(np.isclose(coarse["time"], t))
        bi = np.flatnonzero(np.isclose(fine["time"], t))
        if len(ai) != 1 or len(bi) != 1:
            raise ValueError("Missing observation time")
        val = RegularGridInterpolator(axes, fine["velocity"][bi[0]], bounds_error=False)(q)
        valid = np.isfinite(val).all(axis=-1)
        if not valid.any():
            raise ValueError("Empty common interior support")
        values.append(coarse["velocity"][ai[0]][valid].ravel())
        references.append(val[valid].ravel())
    a, b = np.concatenate(values), np.concatenate(references)
    if np.linalg.norm(b) == 0 or np.linalg.norm(prediction_fine) == 0:
        raise ValueError("Undefined relative L2 denominator")
    return {
        "profile_relative_l2": float(
            np.linalg.norm(prediction_coarse - prediction_fine) / np.linalg.norm(prediction_fine)
        ),
        "common_volume_relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    r, o = args.benchmark.resolve(), args.outputs.resolve()
    c = runpy.run_path(str(r / "convergence/check_baseline.py"))
    comp = runpy.run_path(str(r / "compare.py"))
    protocol = json.loads((r / "convergence/study_protocol.json").read_text())
    gates = protocol["numerical_gates"]
    for path, sha in protocol["source_inputs"].items():
        c["require"](digest(r.parents[1] / path) == sha, f"Frozen source changed: {path}")
    actual = json.loads((o / "comparison_metrics.json").read_text())
    pub = json.loads((r / "outputs/comparison_metrics.json").read_text())
    meshes = (16, 24, 32, 40, 48, 56)
    keys = [f"n{n}_dt1" for n in meshes]
    c["require"](
        len(comp["rows"]) == 72
        and set(actual["metrics"]) == set(keys)
        and set(actual["comparisons"])
        == {f"{a}_to_{b}" for a, b in zip(keys[:4], keys[1:5], strict=True)}
        and actual["experimental_csv_sha256"] == pub["experimental_csv_sha256"],
        "Incorrect locked comparison coverage",
    )
    previous = {**actual, "metrics": {k: actual["metrics"][k] for k in keys[:-1]}}
    match = c["compare_numeric_records"](previous, pub, 1e-8, 1e-13)
    c["require"](match["count"] == 223, "Incomplete published numeric records")
    with (o / "measured_predicted.csv").open(newline="") as f:
        scored = list(csv.DictReader(f))
    c["require"](
        len(scored) == 72
        and all(
            all(s.get(k) == v for k, v in row.items())
            for s, row in zip(scored, comp["rows"], strict=True)
        ),
        "Locked observation CSV mismatch",
    )
    predictions, volumes, diagnostics, faces, overlaps = [], [], {}, {}, {}
    fixed_points = None
    last_fields = None
    pairs = []
    for n, k in zip(meshes, keys, strict=True):
        fields = c["load_fields"](o / f"{k}.npz", n)
        if n < 56:
            diag = c["read_diagnostics"](o / f"{k}_diagnostics.json", n)
        else:
            diag = json.loads((o / f"{k}_diagnostics.json").read_text())
            stride = round(2 * n / 0.12)
            c["require"](
                diag["shape"] == [n, n, 2 * n]
                and diag["steps"] == 6 * stride
                and diag["record_every"] == stride
                and math.isclose(diag["dt"], 12 / (6 * stride), rel_tol=0, abs_tol=1e-15),
                "New mesh metadata mismatch",
            )
            for key in (
                "runtime_s",
                "max_divergence",
                "max_normal_wall_velocity",
                "max_cfl",
                "max_momentum_update_defect",
            ):
                v = diag[key]
                c["require"](
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(v)
                    and v >= 0,
                    "Invalid new diagnostic",
                )
            c["require"](diag["runtime_s"] > 0, "Missing runtime")
        face = c["face_checks"](fields, n)
        c["require"](
            face["final_max_divergence_U_over_B"] <= gates["max_divergence_U_over_B"]
            and face["final_max_normal_wall_velocity_over_U"]
            <= gates["max_normal_wall_velocity_over_U"]
            and abs(face["final_signed_net_boundary_flux_over_UB2"])
            <= gates["max_signed_net_boundary_flux_over_UB2"]
            and face["final_face_to_cell_velocity_max_abs_error_over_U"] <= 1e-12
            and diag["max_divergence"] <= gates["max_divergence_U_over_B"]
            and diag["max_normal_wall_velocity"] <= gates["max_normal_wall_velocity_over_U"]
            and diag["max_cfl"] < gates["max_CFL"],
            "Conservation or stability limit exceeded",
        )
        pred, overlap = c["predictions_and_overlap"](fields, comp["rows"], comp["profile"])
        np.testing.assert_allclose(pred, [float(s[k]) for s in scored], rtol=1e-12, atol=1e-14)
        if fixed_points is None:
            fixed_points = fields["coordinates"].reshape(-1, 3).copy()
        volumes.append(c["fixed_volume_vector"](fields, fixed_points))
        if last_fields is not None:
            pair = adjacent_pair(last_fields, fields, predictions[-1], pred)
            if n < 56:
                expected = actual["comparisons"][f"n{meshes[len(predictions) - 1]}_dt1_to_{k}"]
                c["compare_numeric_records"](pair, expected, 1e-12, 1e-14)
            pairs.append(pair)
        predictions.append(pred)
        last_fields = fields
        diagnostics[k], faces[k], overlaps[k] = diag, face, overlap
    metrics = actual["metrics"][keys[-1]]
    independently = comp["metric"](predictions[-1], comp["meas"])
    c["compare_numeric_records"](independently, metrics, 1e-12, 1e-14)
    report = {
        "base": protocol["source_main"],
        "protocol_sha256": digest(r / "convergence/study_protocol.json"),
        "published_baseline_numeric_reproduction": match,
        "scope": "Canonical closed water cavity, six meshes; n56 new, n48 fresh replay, n16 staged fresh, n24/n32/n40 restored prior runs; n32_dt2 published reference only.",
        "native_diagnostics": diagnostics,
        "independent_final_faces": faces,
        "illustrative_marker_overlap_count": overlaps,
        "n56_marker_metrics": metrics,
        "n56_rmse_mm_s": 18 * metrics["rmse_over_lid"],
        "adjacent_pairs": {
            f"n{a}_dt1_to_n{b}_dt1": pair
            for a, b, pair in zip(meshes[:-1], meshes[1:], pairs, strict=True)
        },
        "fixed_support_profile_order": c["order_diagnostic"](predictions, meshes),
        "fixed_support_volume_order": c["order_diagnostic"](volumes, meshes),
        "baseline_reproduction": "PASS",
        "spatial": c["spatial_verdict"](pairs, None, True, gates),
        "limits": "No finest-grid half-step execution, no mesh independence or qualification claim.",
        "outputs": {
            a.name: {"sha256": digest(a), "bytes": a.stat().st_size}
            for a in sorted(o.iterdir())
            if a.is_file() and a != args.report.resolve()
        },
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Published values",
        match,
        "n56",
        metrics["relative_l2"],
        report["n56_rmse_mm_s"],
        "pair",
        pairs[-1],
        "spatial",
        report["spatial"],
    )


if __name__ == "__main__":
    main()
