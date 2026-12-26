"""Check the staged, fixed-input civilian cavity reproduction from saved fields.

This script only reads existing numerical artifacts. It does not run a solver,
fit measurements, download archives, or certify spatial convergence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import runpy
import zipfile
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks" / "native_closed_box"
PROTOCOL = Path(__file__).with_name("study_protocol.json")
MESHES = (16, 24, 32, 40)
TIMES = (4, 8, 12)
FIELD_KEYS = {
    "coordinates",
    "time",
    "velocity",
    "pressure_correction",
    "face_x",
    "face_y",
    "face_z",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric_records(obj, path=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from numeric_records(value, (*path, key))
    elif isinstance(obj, (float, int)) and not isinstance(obj, bool):
        yield path, obj


def compare_numeric_records(actual, expected, rtol, atol):
    deltas = []
    for path, value in numeric_records(actual):
        reference = expected
        for key in path:
            require(
                isinstance(reference, dict) and key in reference,
                f"Unknown published metric: {path}",
            )
            reference = reference[key]
        require(
            isinstance(reference, (float, int)) and not isinstance(reference, bool),
            f"Non-numeric published metric: {path}",
        )
        require(
            math.isclose(value, reference, rel_tol=rtol, abs_tol=atol),
            f"Published metric mismatch: {path}",
        )
        deltas.append(abs(value - reference))
    require(deltas, "No numeric comparison metrics")
    return {"count": len(deltas), "max_absolute_delta": max(deltas)}


def load_fields(path, n):
    # Bounded known NPZ layout; no pickled objects or extracted paths.
    require(path.stat().st_size <= 128_000_000, "Compressed field archive too large")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(
            {m.filename for m in members} == {f"{k}.npy" for k in FIELD_KEYS}
            and len(members) == len(FIELD_KEYS),
            "Unexpected field archive members",
        )
        require(
            sum(m.file_size for m in members) <= 512_000_000, "Expanded field archive too large"
        )
    with np.load(path, allow_pickle=False) as raw:
        fields = {key: raw[key] for key in FIELD_KEYS}
    shape = (n, n, 2 * n)
    expected = {
        "coordinates": (*shape, 3),
        "time": (7,),
        "velocity": (7, *shape, 3),
        "pressure_correction": (7, *shape),
        "face_x": (n + 1, n, 2 * n),
        "face_y": (n, n + 1, 2 * n),
        "face_z": (n, n, 2 * n + 1),
    }
    for key, array in fields.items():
        require(array.shape == expected[key], f"Unexpected {key} shape")
        require(
            np.issubdtype(array.dtype, np.floating) and np.isfinite(array).all(),
            f"Invalid {key} data",
        )
    require(
        np.allclose(fields["time"], np.arange(0, 13, 2), rtol=0, atol=1e-12),
        "Unexpected saved times",
    )
    coords = fields["coordinates"]
    for axis, count in enumerate(shape):
        index = [1, 1, 1]
        index[axis] = count
        reference = ((np.arange(count) + 0.5) / n).reshape(index)
        require(
            np.allclose(coords[..., axis], reference, rtol=0, atol=1e-12),
            "Unexpected Cartesian coordinates",
        )
    return fields


def face_checks(fields, n):
    faces = tuple(fields[k] for k in ("face_x", "face_y", "face_z"))
    divergence = sum(np.diff(face, axis=axis) * n for axis, face in enumerate(faces))
    centred = []
    outward = []
    normal = []
    for axis, face in enumerate(faces):
        first, last = np.take(face, 0, axis=axis), np.take(face, -1, axis=axis)
        normal.extend([float(np.max(abs(first))), float(np.max(abs(last)))])
        outward.append(float((last.sum() - first.sum()) / n**2))
        centred.append(
            (
                np.take(face, range(face.shape[axis] - 1), axis=axis)
                + np.take(face, range(1, face.shape[axis]), axis=axis)
            )
            * 0.5
        )
    return {
        "final_max_divergence_U_over_B": float(np.max(abs(divergence))),
        "final_max_normal_wall_velocity_over_U": max(normal),
        "final_signed_net_boundary_flux_over_UB2": sum(outward),
        "final_face_to_cell_velocity_max_abs_error_over_U": float(
            np.max(abs(np.stack(centred, axis=-1) - fields["velocity"][-1]))
        ),
    }


def read_diagnostics(path, n):
    actual = json.loads(path.read_text())
    stride = round(2 * n / 0.12)
    require(
        actual["shape"] == [n, n, 2 * n]
        and actual["steps"] == 6 * stride
        and actual["record_every"] == stride,
        "Diagnostics mesh/time metadata mismatch",
    )
    require(
        math.isclose(actual["dt"], 12 / (6 * stride), rel_tol=0, abs_tol=1e-15),
        "Time step mismatch",
    )
    for key in (
        "runtime_s",
        "max_divergence",
        "max_normal_wall_velocity",
        "max_cfl",
        "max_momentum_update_defect",
    ):
        value = actual[key]
        require(
            isinstance(value, (float, int))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0,
            f"Invalid diagnostics value: {key}",
        )
    require(actual["runtime_s"] > 0, "Missing run time")
    published = json.loads((BENCHMARK / "outputs" / path.name).read_text())
    compare_numeric_records(
        {k: v for k, v in actual.items() if k != "runtime_s"}, published, 1e-8, 1e-13
    )
    return actual


def predictions_and_overlap(fields, rows, profile):
    values, overlaps = [], []
    for row in rows:
        component = row["component"]
        pos = float(row["y"] if component == "ux" else row["x"])
        coord, sampled = profile(fields, float(row["time"]), float(row["z_solver"]), component)
        values.append(float(np.interp(pos, coord, sampled)))
        centre = float(row["velocity_over_lid_speed"])
        dx = float(row["digitization_position_bound"])
        dy = float(row["digitization_velocity_bound"]) + 0.03 * abs(centre)
        low, high = max(0.0, pos - dx), min(1.0, pos + dx)
        interval = np.r_[low, coord[(coord > low) & (coord < high)], high]
        pred = np.interp(interval, coord, sampled)
        overlaps.append(bool(pred.min() <= centre + dy and pred.max() >= centre - dy))
    return np.asarray(values), sum(overlaps)


def verify_adjacent_pair(coarse, fine, coarse_prediction, fine_prediction, recorded, rtol, atol):
    """Independently check the published pair convention on common interior support."""
    q, qb = coarse["coordinates"], fine["coordinates"]
    axes = (qb[:, 0, 0, 0], qb[0, :, 0, 1], qb[0, 0, :, 2])
    values, references = [], []
    for t in TIMES:
        ai = np.flatnonzero(np.isclose(coarse["time"], t))
        bi = np.flatnonzero(np.isclose(fine["time"], t))
        require(len(ai) == len(bi) == 1, "Missing or ambiguous observation time")
        interp = RegularGridInterpolator(axes, fine["velocity"][bi[0]], bounds_error=False)
        sampled = interp(q)
        valid = np.isfinite(sampled).all(axis=-1)
        require(valid.any(), "Empty common interior support")
        values.append(coarse["velocity"][ai[0]][valid].ravel())
        references.append(sampled[valid].ravel())
    a, b = np.concatenate(values), np.concatenate(references)
    profile_norm, volume_norm = np.linalg.norm(fine_prediction), np.linalg.norm(b)
    require(
        np.isfinite(profile_norm)
        and profile_norm > 0
        and np.isfinite(volume_norm)
        and volume_norm > 0,
        "Undefined relative L2 denominator",
    )
    pair = {
        "profile_relative_l2": float(
            np.linalg.norm(coarse_prediction - fine_prediction) / profile_norm
        ),
        "common_volume_relative_l2": float(np.linalg.norm(a - b) / volume_norm),
    }
    require(
        isinstance(recorded, dict) and set(recorded) == set(pair), "Unexpected pair metric coverage"
    )
    compare_numeric_records(pair, recorded, rtol, atol)
    return pair


def fixed_volume_vector(fields, points):
    xyz = fields["coordinates"]
    axes = (xyz[:, 0, 0, 0], xyz[0, :, 0, 1], xyz[0, 0, :, 2])
    return np.concatenate(
        [
            RegularGridInterpolator(
                axes,
                fields["velocity"][np.flatnonzero(np.isclose(fields["time"], t))[0]],
                bounds_error=True,
            )(points).ravel()
            for t in TIMES
        ]
    )


def order_diagnostic(vectors, meshes):
    """Unequal-ratio diagnostic on fixed support, not an asymptotic-order claim."""
    result = []
    for i in range(len(meshes) - 2):
        h1, h2, h3 = (1 / n for n in meshes[i : i + 3])
        a, b = vectors[i] - vectors[i + 1], vectors[i + 1] - vectors[i + 2]
        d1, d2 = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        cosine = float(np.dot(a, b) / (d1 * d2)) if d1 > 0 and d2 > 0 else None
        p = None
        reason = "Difference directions are not sufficiently aligned for a scalar leading-error diagnostic"
        if cosine is None:
            reason = "A difference norm is zero; scalar leading-error diagnostic undefined"
        elif cosine >= 0.9 and d1 <= d2:
            reason = "Difference norms do not decrease under refinement"
        elif cosine >= 0.9 and d1 > d2:

            def residual(order, h1=h1, h2=h2, h3=h3, d1=d1, d2=d2):
                return (h1**order - h2**order) / (h2**order - h3**order) - d1 / d2

            if residual(0.001) * residual(8.0) < 0:
                p = float(brentq(residual, 0.001, 8.0))
                reason = "Positive effective order on fixed support only; asymptotic regime not established"
            else:
                reason = "No positive effective order in the diagnostic interval [0.001, 8]"
        result.append(
            {
                "meshes": list(meshes[i : i + 3]),
                "difference_norms": [d1, d2],
                "direction_cosine": cosine,
                "effective_order": p,
                "interpretation": reason,
            }
        )
    return result


def spatial_verdict(pairs, temporal, conservative, gates):
    if not conservative:
        return "REJECT"
    count = gates["required_consecutive_spatial_pairs"]
    spatial_ok = len(pairs) >= count and all(
        p["profile_relative_l2"] <= gates["profile_relative_l2_max"]
        and p["common_volume_relative_l2"] <= gates["common_volume_relative_l2_max"]
        for p in pairs[-count:]
    )
    temporal_ok = (
        temporal is not None
        and temporal["profile_relative_l2"] <= gates["fixed_mesh_half_step_profile_relative_l2_max"]
        and temporal["common_volume_relative_l2"]
        <= gates["fixed_mesh_half_step_volume_relative_l2_max"]
    )
    return "PASS" if spatial_ok and temporal_ok else "REVIEW"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    gates = protocol["numerical_gates"]
    for path, sha in protocol["source_inputs"].items():
        require(digest(ROOT / path) == sha, f"Frozen input changed: {path}")
    comparison = runpy.run_path(str(BENCHMARK / "compare.py"))
    rows = comparison["rows"]
    require(len(rows) == 72, "Locked observation count mismatch")
    actual = json.loads((args.outputs / "comparison_metrics.json").read_text())
    expected = json.loads((BENCHMARK / "outputs" / "comparison_metrics.json").read_text())
    keys = [f"n{n}_dt1" for n in MESHES]
    pair_keys = [f"{a}_to_{b}" for a, b in zip(keys[:-1], keys[1:], strict=True)]
    require(
        actual["experimental_csv_sha256"]
        == protocol["experiment"]["canonical_crlf_observation_sha256"]
        and set(actual["metrics"]) == set(keys)
        and set(actual["comparisons"]) == set(pair_keys),
        "Unexpected staged comparison scope",
    )
    matches = compare_numeric_records(
        actual,
        expected,
        gates["reproduction_metric_relative_tolerance"],
        gates["reproduction_metric_absolute_tolerance"],
    )
    require(matches["count"] == 178, "Incomplete staged metric set")
    with (args.outputs / "measured_predicted.csv").open(newline="") as stream:
        scored = list(csv.DictReader(stream))
    require(len(scored) == len(rows), "Prediction CSV row count mismatch")
    require(
        all(
            all(s.get(k) == v for k, v in row.items()) for s, row in zip(scored, rows, strict=True)
        ),
        "Prediction CSV marker data changed",
    )
    diagnostics, predictions, volumes, files = {}, [], [], {}
    conservative = True
    fixed_points = None
    previous_fields = None
    previous_key = None
    recomputed_pairs = {}
    for n, key in zip(MESHES, keys, strict=True):
        field = args.outputs / f"{key}.npz"
        diag = args.outputs / f"{key}_diagnostics.json"
        fields = load_fields(field, n)
        observed = read_diagnostics(diag, n)
        checks = face_checks(fields, n)
        passed = (
            checks["final_max_divergence_U_over_B"] <= gates["max_divergence_U_over_B"]
            and checks["final_max_normal_wall_velocity_over_U"]
            <= gates["max_normal_wall_velocity_over_U"]
            and abs(checks["final_signed_net_boundary_flux_over_UB2"])
            <= gates["max_signed_net_boundary_flux_over_UB2"]
            and checks["final_face_to_cell_velocity_max_abs_error_over_U"] <= 1e-12
            and observed["max_divergence"] <= gates["max_divergence_U_over_B"]
            and observed["max_normal_wall_velocity"] <= gates["max_normal_wall_velocity_over_U"]
            and observed["max_cfl"] < gates["max_CFL"]
        )
        conservative = conservative and passed
        prediction, overlaps = predictions_and_overlap(fields, rows, comparison["profile"])
        require(
            np.allclose(prediction, [float(s[key]) for s in scored], rtol=1e-12, atol=1e-13),
            "Field/prediction CSV mismatch",
        )
        pred_metrics = comparison["metric"](prediction, comparison["meas"])
        compare_numeric_records(pred_metrics, actual["metrics"][key], 1e-8, 1e-13)
        diagnostics[key] = {
            "cells": 2 * n**3,
            "run_diagnostics": observed,
            "independent_final_face_checks": checks,
            "conservation_gate_pass": passed,
            "illustrative_marker_band_overlap_count": overlaps,
            "illustrative_marker_band_total": len(rows),
        }
        if previous_fields is not None:
            pair_key = f"{previous_key}_to_{key}"
            recomputed_pairs[pair_key] = verify_adjacent_pair(
                previous_fields,
                fields,
                predictions[-1],
                prediction,
                actual["comparisons"][pair_key],
                gates["reproduction_metric_relative_tolerance"],
                gates["reproduction_metric_absolute_tolerance"],
            )
        previous_fields, previous_key = fields, key
        predictions.append(prediction)
        if fixed_points is None:
            fixed_points = fields["coordinates"].copy()
        volumes.append(fixed_volume_vector(fields, fixed_points))
        for path in (field, diag):
            files[path.name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    for name in (
        "comparison_metrics.json",
        "measured_predicted.csv",
        "profile_comparison.png",
        "native_3d_slices.png",
    ):
        path = args.outputs / name
        files[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    result = {
        "schema": "native-closed-box-staged-baseline/v1",
        "protocol_sha256": digest(PROTOCOL),
        "baseline_reproduction": "PASS" if conservative else "REJECT",
        "spatial_convergence": spatial_verdict(
            [recomputed_pairs[k] for k in pair_keys], None, conservative, gates
        ),
        "numeric_matches": matches,
        "independent_adjacent_pair_checks": recomputed_pairs,
        "comparison": actual,
        "mesh_diagnostics": diagnostics,
        "fixed_support_order_diagnostics": {
            "profile": order_diagnostic(predictions, MESHES),
            "volume_at_fixed_n16_cell_centres": order_diagnostic(volumes, MESHES),
            "interpretation": "Unequal-ratio effective-order checks only; no asymptotic claim or GCI.",
        },
        "artifacts": files,
        "limits": "No fresh n48 or n32 half-step in this stage; no fine-grid convergence, physical force balance, pressure/spanwise measurement validation, confidence interval, VeriPhysics assessment, or industrial qualification.",
    }
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"Baseline {result['baseline_reproduction']}; spatial {result['spatial_convergence']}; matched {matches['count']} numeric metrics"
    )


if __name__ == "__main__":
    main()
