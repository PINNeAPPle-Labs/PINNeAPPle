"""Civil thermal expansion of anchored thin laboratory coupon."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_thermoelastic_coupon import (
    ThermoCouponConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "civil_thermoelastic_coupon"
FIELDS = {"temperature_rise_k": "K", "ux_m": "m", "uy_m": "m"}
KEYS = (
    "heat_free_relative",
    "heat_balance_relative",
    "thermal_boundary_relative",
    "temperature_bound_relative",
    "heat_energy_relative",
    "mechanical_free_relative",
    "fixed_relative",
    "force_relative",
    "moment_relative",
    "mechanical_energy_relative",
)


def config_for(g, o):
    return ThermoCouponConfig(n=32, **g, **o)


def geometry(c, r):
    p = r["points"]
    xy = p[np.unique(r["boundary_edges"])]
    points = np.vstack(
        [np.column_stack((xy, np.full(len(xy), z))) for z in (-c.thickness / 2, c.thickness / 2)]
    )
    return points, np.repeat([[0.0, 0, -1], [0.0, 0, 1]], len(xy), axis=0)


def write_geometry(c, r, folder):
    p = r["points"]
    cells = r["cells"]
    boundary = p[r["boundary_edges"][:, 0]]
    # SCAD reproduces exact piecewise-linear native outline, mm, physical thickness.
    points = ",\n".join(f"[{x * 1000:.12g},{y * 1000:.12g}]" for x, y in boundary)
    (folder / "coupon.scad").write_text(
        f"// Native piecewise-linear civil thin coupon outline, mm\nlinear_extrude(height={c.thickness * 1000:.12g}, center=true) polygon(points=[\n{points}\n]);\n"
    )
    (folder / "native_midplane.obj").write_text(
        "# Actual solved midplane Q4 mesh, metres\n"
        + "".join(f"v {x:.16g} {y:.16g} 0\n" for x, y in p)
        + "".join("f " + " ".join(str(i + 1) for i in cell) + "\n" for cell in cells)
    )


def targets(r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), np.column_stack(
        (r["temperature_rise"], r["displacement"])
    )


def native_check(d):
    if max(v for k, v in d.items() if k.endswith("_relative")) > 1e-8:
        raise ValueError(f"Native thermoelastic screen failed: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        boundary_points_m=p,
    )
    write_geometry(c, r, folder)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native Q4 conduction then plane stress thermal strain, full quadrature",
                "scope": "Civil static one-way thermoelastic coupon, stress-free temperature reference zero, clamped cold end, insulated sides and free mechanical sides/hot end; no plasticity, buckling, dynamics, temperature-dependent coupling or qualification.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config or config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Archived thermoelastic targets mismatch")
        d = audit(c, r)
    if screen:
        native_check(d)
    return d


def predicted_ledger(c, predicted):
    return diagnostics(c, predicted[:, 0], predicted[:, 1:])


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil thermal expansion thin coupon",
        domain="civil static thermoelasticity",
        fields=FIELDS,
        field_scale=(30.0, 5e-5, 1e-4),
        characteristic_length_m=0.35,
        tolerance=0.1,
        geometry_params={
            "length": (0.30, 0.45),
            "grip_width": (0.085, 0.13),
            "gauge_ratio": (0.65, 0.85),
            "thickness": (0.0015, 0.003),
        },
        operating_params={
            "E": (50e9, 100e9),
            "nu": (0.18, 0.32),
            "alpha": (12e-6, 25e-6),
            "conductivity": (35.0, 120.0),
            "hot_rise": (20.0, 60.0),
        },
        reference={
            "name": "Native Q4 conduction and thermal eigenstrain; independent free/fixed/uniform/linear heat controls",
            "implements": "solver",
            "provenance": "Ordinary civil thin thermoelastic material coupon; no qualification.",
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
    c = ThermoCouponConfig()
    cases = {f"grid_{n}": replace(c, n=n) for n in (4, 8, 12, 16, 24, 32, 40)}
    cases.update(
        rectangular=replace(c, gauge_ratio=1),
        free_uniform=replace(c, cold_rise=c.hot_rise, support="free"),
        fixed_uniform=replace(c, cold_rise=c.hot_rise, support="fixed"),
        zero_thermal_strain=replace(c, alpha=0),
    )
    results = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[name] = d
    gates = {}
    for key in (
        "heat_hot_w",
        "strain_energy_j",
        "max_displacement_m",
        "mean_top_uy_m",
        "mean_temperature_rise_k",
    ):
        a, b = results["grid_32"][key], results["grid_40"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.04, "passed": change <= 0.04}
    d = {
        "resolutions": results,
        "sensitivity": gates,
        "scope": "Global mesh sensitivity and independent rectangle heat/uniform free/fixed analytic controls; no local corner stress convergence.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
