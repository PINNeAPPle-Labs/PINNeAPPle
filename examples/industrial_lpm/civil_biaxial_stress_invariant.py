"""Native civil biaxial plane-stress coupon with von Mises invariant."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_biaxial_stress_invariant import (
    BiaxialConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "civil_biaxial_stress_invariant"
FIELDS = {"ux_m": "m", "uy_m": "m", "von_mises_pa": "Pa"}
KEYS = (
    "free_relative",
    "force_relative",
    "moment_relative",
    "applied_force_relative",
    "applied_moment_relative",
    "fixed_relative",
    "support_reaction_relative",
    "energy_relative",
    "area_relative",
    "constitutive_relative",
    "sigma_zz_relative",
    "invariant_relative",
    "learned_vm_relative",
    "negative_vm_relative",
)


def config_for(g, o):
    return BiaxialConfig(n=16, **g, **o)


def geometry(c, r):
    p = r["points"]
    xy = p[np.unique(r["boundary_edges"])]
    points = np.vstack(
        [np.column_stack((xy, np.full(len(xy), z))) for z in (-c.thickness / 2, c.thickness / 2)]
    )
    return points, np.repeat([[0.0, 0, -1], [0.0, 0, 1]], len(xy), axis=0)


def write_geometry(c, r, folder):
    p = r["points"]
    edges = r["boundary_edges"]
    tags = r["boundary_tags"]
    outer = p[edges[tags != 3, 0]]
    inner = p[edges[tags == 3, 0]]

    def fmt(points):
        return ",".join(f"[{x * 1000:.12g},{y * 1000:.12g}]" for x, y in points)

    face = "polygon(points=[" + fmt(outer) + "]);"
    if len(inner):
        face = "difference(){" + face + "polygon(points=[" + fmt(inner) + "]);}"
    (folder / "coupon.scad").write_text(
        "// Native faceted civil coupon outline in mm, actual through opening\nlinear_extrude(height="
        + str(c.thickness * 1000)
        + ",center=true){"
        + face
        + "}\n"
    )
    (folder / "native_midplane.obj").write_text(
        "# Actual Q4 midplane, metres\n"
        + "".join(f"v {x:.16g} {y:.16g} 0\n" for x, y in p)
        + "".join("f " + " ".join(str(i + 1) for i in row) + "\n" for row in r["cells"])
    )


def targets(r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), np.column_stack(
        (r["displacement"], r["nodal_vm"])
    )


def native_check(d):
    if max(v for k, v in d.items() if k.endswith("_relative")) > 1e-8:
        raise ValueError(f"Native civil biaxial coupon screen failed: {d}")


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
                "solver": "Shared full quadrature mapped Q4 plane stress, independent 3D principal-stress eigensystem; true self-equilibrated outer tractions and free hole",
                "scope": "Ordinary static civil thin material coupon, small strain, linear isotropic elasticity, no yield/failure rating or calibration. Nodal invariant of volume-weighted recovered nodal stress, not direct nodal stress or exact boundary stress.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Archived biaxial targets mismatch")
        d = audit(c, r)
    if screen:
        native_check(d)
    return d


def predicted_ledger(c, predicted):
    return diagnostics(c, predicted[:, :2], predicted[:, 2])


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil biaxial static plane-stress coupon and invariant",
        domain="civil material laboratory elasticity",
        fields=FIELDS,
        field_scale=(1e-5, 1e-5, 1e6),
        characteristic_length_m=0.70,
        tolerance=0.10,
        geometry_params={
            "width_m": (0.60, 0.85),
            "height_m": (0.40, 0.55),
            "radius_m": (0.055, 0.09),
            "thickness": (0.002, 0.004),
        },
        operating_params={
            "E": (50e9, 100e9),
            "nu": (0.20, 0.34),
            "sx": (0.6e6, 1.5e6),
            "sy": (0.3e6, 0.9e6),
            "tau": (-0.25e6, 0.25e6),
        },
        reference={
            "name": "Shared native mapped Q4 biaxial plane stress, independent 3D principal invariant and affine exact control",
            "implements": "solver",
            "provenance": "Civil low-load material coupon, no failure, rating or qualification",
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
    c = BiaxialConfig()
    cases = {f"grid_{n}": replace(c, n=n) for n in (4, 8, 12, 16, 24, 32)}
    cases.update(
        rectangular=replace(c, radius_m=0),
        equibiaxial=replace(c, radius_m=0, sy=c.sx, tau=0),
        pure_shear=replace(c, radius_m=0, sx=0, sy=0),
        zero=replace(c, sx=0, sy=0, tau=0),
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
    for key in ("elastic_energy_j", "peak_gauss_vm_pa", "mean_gauss_vm_pa", "max_displacement_m"):
        a, b = results["grid_24"][key], results["grid_32"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.05, "passed": change <= 0.05}
    d = {
        "resolutions": results,
        "sensitivity": gates,
        "scope": "Civil coupon global quantities and independent plane-stress mixed biaxial/shear invariant exact limits only, no local failure or yield.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
