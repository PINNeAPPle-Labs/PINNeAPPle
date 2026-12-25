"""Separate civilian low-service water-plumbing elastic ring LPM evidence."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_water_pipe_elastic_ring import (
    WaterRingConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_water_pipe_elastic_ring"
FIELDS = {"ux_m": "m", "uy_m": "m"}
# Deliberately no alias to legacy high-pressure cylinder/contact cases.
LIMITS = {
    "displacement_relative_l2": 0.03,
    "stress_relative_l2": 0.08,
    "weak_balance_relative": 1e-9,
    "constraint_relative": 1e-10,
    "reaction_relative": 1e-9,
    "net_force_relative": 1e-10,
    "moment_relative": 1e-10,
    "energy_identity_relative": 1e-9,
    "assembly_energy_relative": 1e-9,
    "area_relative": 0.01,
}


def config_for(g, o):
    return WaterRingConfig(**g, **o)


def geometry(c):
    nodes, _, _ = mesh(c)
    nt = 8 * c.n
    p = np.vstack([nodes[:nt], nodes[-nt:]])
    n = p / np.linalg.norm(p, axis=1)[:, None]
    n[:nt] *= -1
    return np.column_stack([p, np.zeros(len(p))]), np.column_stack([n, np.zeros(len(n))])


def targets(r):
    x = r["nodes_m"]
    return np.column_stack([x, np.zeros(len(x))]), r["displacement_m"]


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(
                f"Native civil low-pressure elastic ring {key}={d[key]} exceeds {limit}"
            )


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        mesh_nodes_m=q,
        quads=r["cells"],
    )
    (folder / "geometry.scad").write_text(
        f"// mm; unit-depth context only, exact circular section\n$fn=128; difference() {{ cylinder(h=1000,r={(c.radius_m + c.wall_m) * 1000}); translate([0,0,-1]) cylinder(h=1002,r={c.radius_m * 1000}); }}\n"
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Civil low-service water plumbing plane strain Q4 finite element solve\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native SciPy sparse plane-strain Q4 elasticity, 2×2 Gauss quadrature, polygon pressure traction per unit axial depth",
                configuration=asdict(c),
                diagnostics=d,
                scope="Ordinary illustrative static low-service-pressure civilian water plumbing only. Plane strain section, circular CAD context and polygon FE mesh. No material qualification, allowable pressure, actual rating, optimization, failure, high-pressure equipment or weapon. Legacy thick_walled_cylinder_lame and cilindro_lame are explicitly excluded, untouched and not validated; no alias.",
                licence="Apache-2.0",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Native civil water pipe archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    nodes, _, _ = mesh(c)
    q2 = np.column_stack([nodes, np.zeros(len(nodes))])
    if np.asarray(pred).shape != nodes.shape or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete civil water ring nodal field required")
    return diagnostics(c, np.asarray(pred, float))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil low-service-pressure water plumbing elastic ring",
        domain="illustrative civil water service static plane strain section",
        fields=FIELDS,
        field_scale=(2.5e-5, 2.5e-5),
        characteristic_length_m=0.15,
        tolerance=0.1,
        geometry_params={"radius_m": (0.04, 0.06), "wall_m": (0.01, 0.018)},
        operating_params={
            "modulus_pa": (2e9, 3.5e9),
            "nu": (0.33, 0.41),
            "pressure_pa": (100000.0, 250000.0),
        },
        reference={
            "name": "Native civil low-service water ring Q4 FE",
            "implements": "solver",
            "provenance": "Synthetic illustrative ordinary low water-service pressure, independent elastic limit only; no rating or legacy high-pressure mapping.",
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
    c = WaterRingConfig()
    cases = {f"mesh_{n}": replace(c, n=n) for n in (2, 4, 8, 16)}
    cases.update(
        {
            "lower_service_pressure": replace(c, pressure_pa=100000.0),
            "different_material": replace(c, modulus_pa=3.5e9),
            "different_section": replace(c, radius_m=0.06, wall_m=0.015),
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
    orders = {
        metric: [
            float(np.log2(res[f"mesh_{n}"][metric] / res[f"mesh_{2 * n}"][metric]))
            for n in (2, 4, 8)
        ]
        for metric in ("displacement_relative_l2", "stress_relative_l2")
    }
    d = dict(
        cases=res,
        observed_orders=orders,
        scope="Separate ordinary low-service civil water plumbing plane strain elastic reference; no legacy mapping or rating. Coarse failures retained.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
