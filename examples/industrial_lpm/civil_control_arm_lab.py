"""Civil A-arm material coupon native LPM; illustrative fatigue index only."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_control_arm_lab import (
    LIMITATIONS,
    CivilArmConfig,
    audit,
    damage,
    solve,
)

CASE_NAME = "civil_control_arm_cyclic_lab"
FIELDS = {
    "block1_displacement_m": "m",
    "block2_displacement_m": "m",
    "block1_equivalent_amplitude_pa": "Pa",
    "block2_equivalent_amplitude_pa": "Pa",
    "log1p_scaled_cycle_index": "1",
}
INDEX_SCALE = 1e10


def config_for(g, o):
    return CivilArmConfig(**g, **o)


def targets(r):
    e = r["elements"]
    # Predeclared deterministic uniform element-index query. No interpolation;
    # full tetrahedron and both stress tensors archived, sampled metric only.
    idx = np.unique(np.linspace(0, len(e) - 1, min(1000, len(e)), dtype=int))
    cell = e[idx]
    q = r["nodes_m"][cell].mean(1)
    u = np.linalg.norm(r["displacement_m"][:, cell].mean(2), axis=2)
    amp = r["equivalent_amplitude_pa"][:, idx]
    index = np.log1p(INDEX_SCALE * r["cumulative_index"][idx])
    return q, np.column_stack([u.T, amp.T, index]), idx


def geometry(r):
    vertices = r["nodes_m"]
    faces = r["boundary_triangles"]
    points = vertices[faces]
    n = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    # TetMesh boundary face winding is outward for positive det tets.
    return points.mean(1), n, vertices, faces, r["boundary_group"]


def simulate_native(g, o, folder, *, config=None, beam=False):
    c = config if config is not None else config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c, beam=beam)
    d = audit(c, r, beam=beam)
    p, n, v, t, groups = geometry(r)
    q, y, idx = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y, query_tet_index=idx)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=v,
        surface_triangles=t,
        groups=groups,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Gmsh OCC conforming native P1 solid tetrahedral linear elasticity, two fully reversed proportional blocks",
                "configuration": asdict(c),
                "diagnostics": d,
                "beam": beam,
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "At most 1000 deterministic actual tetrahedron centroids; full stress and strain tensors retained. Scalar log1p(1e10*cumulative illustrative cycle index), not a life prediction. No point stress extrapolation.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    # Preserve bore groups in geometry context using deterministic stratified
    # fixed budget; all boundary faces are in the native geometry archive.
    keep = []
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        cap = 350 if group == 0 else 100
        keep.extend(ids[np.unique(np.linspace(0, len(ids) - 1, min(cap, len(ids)), dtype=int))])
    return p[keep], n[keep], q, y


def audit_native(path, g, o, q, target, *, config=None, beam=False):
    c = config if config is not None else config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target", "query_tet_index")}
        q2, y, idx = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.array_equal(a["query_tet_index"], idx)
        ):
            raise ValueError("native arm query/target mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-8
        ):
            raise ValueError("native arm dataset mismatch")
        return audit(c, r, beam=beam)


def prediction_gates(c, pred):
    amp = pred[:, 2:4].T
    # Negative raw amplitude is reported; only nonnegative amplitude rows
    # permit evaluation of the power-law identity; no label clipping.
    valid = np.all(amp >= 0, axis=0)
    if np.any(valid):
        counts = np.array([c.cycles1, c.cycles2])[:, None]
        expected = np.log1p(
            INDEX_SCALE
            * (2 * counts * (amp[:, valid] / c.fatigue_coeff_pa) ** (-1 / c.fatigue_exponent)).sum(
                0
            )
        )
        mismatch = float(np.max(abs(pred[valid, 4] - expected)))
    else:
        mismatch = 1e30
    return {
        "negative_displacement_m": float(max(0.0, -pred[:, :2].min())),
        "negative_amplitude_pa": float(max(0.0, -amp.min())),
        "negative_log_index": float(max(0.0, -pred[:, 4].min())),
        "illustrative_index_identity": mismatch,
        "amplitude_invalid_fraction": float(np.mean(~valid)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil A-arm cyclic elastic material laboratory coupon",
        domain="civil passenger-car component material laboratory",
        fields=FIELDS,
        field_scale=(0.0001, 0.0001, 1e7, 1e7, 10.0),
        characteristic_length_m=0.27,
        tolerance=0.10,
        geometry_params={
            "length_m": (0.24, 0.30),
            "pivot_spacing_m": (0.16, 0.20),
            "leg_width_m": (0.033, 0.042),
            "thickness_m": (0.018, 0.024),
            "lug_radius_m": (0.025, 0.030),
            "bore_radius_m": (0.009, 0.012),
        },
        operating_params={
            "vertical_n": (230.0, 350.0),
            "lateral_n": (120.0, 210.0),
            "axial_n": (70.0, 130.0),
            "fatigue_coeff_pa": (480e6, 620e6),
            "fatigue_exponent": (-0.14, -0.11),
        },
        reference={
            "name": "Native Gmsh OCC conforming 3D elastic P1 and independently replayed illustrative cycle index",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = CivilArmConfig()
    result = {}
    for family, sizes in (("arm", (0.013, 0.009, 0.006)), ("beam", (0.012, 0.007, 0.004))):
        ds = {}
        for label, h in zip(("coarse", "medium", "fine"), sizes, strict=True):
            conf = replace(c, mesh_size_m=h)
            path = folder / (family + "_" + label)
            _, _, q, y = simulate_native({}, {}, path, config=conf, beam=family == "beam")
            d = audit_native(
                path / "native_fields.npz", {}, {}, q, y, config=conf, beam=family == "beam"
            )
            with np.load(path / "native_fields.npz", allow_pickle=False) as r:
                d["elements"] = len(r["elements"])
                d["nodes"] = len(r["nodes_m"])
            ds[label] = d
        result[family] = ds
    sensitivity = {}
    for key in (
        "loaded_mean_displacement_m",
        "maximum_amplitude_pa",
        "volume_weighted_index",
        "max_illustrative_index",
    ):
        a, b = [result["arm"][level][key] for level in ("medium", "fine")]
        change = abs(a - b) / max(abs(b), 1e-30)
        sensitivity[key] = {
            "medium_fine_relative": change,
            "threshold": 0.05,
            "passed": bool(change <= 0.05),
        }
    # Illustrate sensitivity of the mathematical index to uncalibrated S-N
    # parameters on identical actual native stress; no inference of life.
    with np.load(folder / "arm_medium" / "native_fields.npz", allow_pickle=False) as r:
        material = {}
        for label, conf in (
            ("nominal", c),
            ("coeff_minus10pct", replace(c, fatigue_coeff_pa=0.9 * c.fatigue_coeff_pa)),
            ("coeff_plus10pct", replace(c, fatigue_coeff_pa=1.1 * c.fatigue_coeff_pa)),
            ("exponent_minus.02", replace(c, fatigue_exponent=c.fatigue_exponent - 0.02)),
            ("exponent_plus.02", replace(c, fatigue_exponent=c.fatigue_exponent + 0.02)),
        ):
            _, _, index = damage(conf, r["stress_pa"])
            material[label] = {
                "max_index": float(index.max()),
                "volume_weighted": float(r["tet_volume_m3"] @ index / r["tet_volume_m3"].sum()),
            }
    out = {
        "resolutions": result,
        "sensitivity": sensitivity,
        "illustrative_material_sensitivity": material,
        "scope": LIMITATIONS,
    }
    (folder / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out
