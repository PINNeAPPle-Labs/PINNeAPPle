"""Civil stationary refractory thermal bridges, native FV grouped study."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_lining_thermal_bridges import (
    LiningConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_lining_thermal_bridges"
FIELDS = {"temperature_k": "K"}
ALIASES = ("pde:refractory_lining",)
LIMITS = {
    "local_flux_relative": 1e-9,
    "global_flux_relative": 1e-9,
    "energy_identity_relative": 1e-9,
    "bounds_error": 1e-12,
}


def config_for(g, o):
    return LiningConfig(**g, **o)


def geometry(c):
    x, z, k = mesh(c)
    pts = []
    normals = []
    for xc in x:
        for zc, sign in ((0, -1), (c.thickness_m, 1)):
            pts.append([xc, 0, zc])
            normals.append([0, 0, sign])
    for zc in z:
        for xc, sign in ((0, -1), (c.width_m, 1)):
            pts.append([xc, 0, zc])
            normals.append([sign, 0, 0])
    return np.asarray(pts), np.asarray(normals)


def targets(r):
    x, z = r["x_edges"], r["z_edges"]
    xx, zz = np.meshgrid((x[:-1] + x[1:]) / 2, (z[:-1] + z[1:]) / 2, indexing="ij")
    return np.column_stack([xx.ravel(), np.zeros(xx.size), zz.ravel()]), r["temperature_k"].reshape(
        -1, 1
    )


def native_check(d):
    for k, lim in LIMITS.items():
        if d[k] > lim:
            raise ValueError(f"Native lining {k}={d[k]} exceeds {lim}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    x, z, k = r["x_edges"], r["z_edges"], r["conductivity_w_m_k"]
    xx, zz = np.meshgrid(x, z, indexing="ij")
    ids = np.arange(xx.size).reshape(xx.shape)
    quads = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(
        -1, 4
    )
    points = np.column_stack([xx.ravel(), np.zeros(xx.size), zz.ravel()])
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        mesh_points_m=points,
        quads=quads,
        conductivity_w_m_k=k,
    )
    # Exact layer and joint boxes, one metre extrusion for CAD context;
    # native physics remains 2D, W per metre unit depth.
    lines = ["// mm; unit-depth extrusion of the 2D numerical section"]
    for i in range(len(x) - 1):
        for j in range(len(z) - 1):
            lines.append(
                f"// k={k[i, j]:.12g} W/(m K)\ntranslate([{x[i] * 1000:.12g},0,{z[j] * 1000:.12g}]) cube([{(x[i + 1] - x[i]) * 1000:.12g},1000,{(z[j + 1] - z[j]) * 1000:.12g}]);"
            )
    (folder / "geometry.scad").write_text("\n".join(lines) + "\n")
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native steady sparse FV solve\n" + json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="SciPy sparse direct cell-centred conservative 2D FV, harmonic interface",
                configuration=asdict(c),
                diagnostics=d,
                production_approved=False,
                scope="Temperature-independent illustrative solid conductivity, staggered working and insulation seams, hot/cold Dirichlet, insulated lateral walls, unit out-of-plane depth; CAD is extrusion only, no 3D physics, degradation, radiation or plant calibration.",
                licence="Apache-2.0",
                aliases=ALIASES,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-5)
        ):
            raise ValueError("Native lining archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    x, z, k = mesh(c)
    r = dict(x_edges=x, z_edges=z, temperature_k=np.zeros(k.shape))
    q2, _ = targets(r)
    if np.asarray(pred).shape != (k.size, 1) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete cell center query required")
    return diagnostics(c, np.asarray(pred).reshape(k.shape))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil multilayer refractory lining with staggered thermal bridges",
        domain="steady 2D civil solid conduction (unit-depth section)",
        fields=FIELDS,
        field_scale=(1000.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={
            "width_m": (0.85, 1.2),
            "thickness_m": (0.35, 0.55),
            "seam_fraction": (0.025, 0.075),
        },
        operating_params={
            "seam_ratio": (1.5, 7.0),
            "T_hot": (1100.0, 1500.0),
            "T_cold": (300.0, 400.0),
            "conductivity_scale": (0.8, 1.2),
        },
        reference={
            "name": "Conservative heterogeneous lining FV",
            "implements": "solver",
            "provenance": "Synthetic illustrative constants, exact material interfaces, no field calibration",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = LiningConfig()
    cases = {f"seams_{n}": replace(c, n=n) for n in (2, 4, 8, 16)}
    cases.update({f"layered_{n}": replace(c, n=n, seam_ratio=1.0) for n in (2, 4, 8, 16)})
    cases.update(
        {
            "low_conductivity_seams": replace(c, seam_ratio=0.5, n=8),
            "larger_seams": replace(c, seam_fraction=0.09, n=8),
            "thin_wall": replace(c, thickness_m=0.35, n=8),
        }
    )
    res = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as e:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(e)
        res[name] = d
    convergence = {}
    for metric in ("heat_out_w", "cold_face_peak_flux_w_m2", "transverse_heat_w"):
        a = res["seams_8"][metric]
        b = res["seams_16"][metric]
        change = abs(a - b) / max(abs(b), 1e-12)
        convergence[metric] = {
            "relative_change": change,
            "limit": 0.05,
            "pass": bool(change <= 0.05),
        }
    d = {
        "cases": res,
        "finest_mesh_change": convergence,
        "scope": "Mesh-sensitive 2D steady reference; no time integration. Uncalibrated constants and prescribed face temperatures.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
