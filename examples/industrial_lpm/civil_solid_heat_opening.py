"""Civil stationary 3D volumetrically heated solid with rectangular opening."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_solid_heat_opening import (
    SolidHeatConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_solid_heat_opening"
FIELDS = {"temperature_rise_k": "K"}
ALIASES = ("pde:steady_heat_conduction_3d",)
LIMITS = {
    "volume_relative": 1e-12,
    "source_relative": 1e-12,
    "global_balance_relative": 1e-9,
    "local_balance_relative": 1e-9,
    "energy_identity_relative": 1e-9,
    "negativity_relative": 1e-12,
}


def config_for(g, o):
    return SolidHeatConfig(**g, **o)


def geometry(c):
    x, y, z, mask, ids, vol = mesh(c)
    edges = (x, y, z)
    centers = [(v[1:] + v[:-1]) / 2 for v in edges]
    pts = []
    normals = []
    for coord in np.argwhere(mask):
        for axis in range(3):
            for sign in (-1, 1):
                nb = coord.copy()
                nb[axis] += sign
                if 0 <= nb[axis] < mask.shape[axis] and mask[tuple(nb)]:
                    continue
                point = [centers[k][coord[k]] for k in range(3)]
                point[axis] = edges[axis][coord[axis] + (sign == 1)]
                normal = np.zeros(3)
                normal[axis] = sign
                pts.append(point)
                normals.append(normal)
    return np.asarray(pts), np.asarray(normals)


def targets(r):
    edges = [r[k] for k in ("x_edges", "y_edges", "z_edges")]
    coords = np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in edges], indexing="ij")
    return np.column_stack([v[r["active"]] for v in coords]), r["temperature_rise_k"].reshape(-1, 1)


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native solid conduction {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    x, yedge, z = r["x_edges"], r["y_edges"], r["z_edges"]
    xx, yy, zz = np.meshgrid(x, yedge, z, indexing="ij")
    nodes = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    ids = np.arange(xx.size).reshape(xx.shape)
    cells = np.argwhere(r["active"])
    # Ordered hexahedral connectivity; compact nodes to exclude unused void nodes.
    hexa = np.column_stack(
        [
            ids[tuple((cells + v).T)]
            for v in (
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            )
        ]
    )
    used, index = np.unique(hexa, return_inverse=True)
    hexa = index.reshape(hexa.shape)
    nodes = nodes[used]
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        mesh_nodes_m=nodes,
        hexahedra=hexa,
    )
    dims = np.array([c.width_m, c.length_m, c.thickness_m]) * 1000
    if c.opening:
        offset = dims[:2] * (1 - c.opening_fraction) / 2
        size = dims[:2] * c.opening_fraction
        scad = f"// mm; exact rectangular through opening\ndifference() {{ cube({dims.tolist()}); translate([{offset[0]}, {offset[1]}, -1]) cube([{size[0]}, {size[1]}, {dims[2] + 2}]); }}\n"
    else:
        scad = f"// mm; no opening analytical control\ncube({dims.tolist()});\n"
    (folder / "geometry.scad").write_text(scad)
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native steady 3D sparse FV solid conduction\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native SciPy sparse finite-volume 3D solid; true active hexahedra, half-cell Robin series resistance",
                configuration=asdict(c),
                diagnostics=d,
                scope="Civil volumetrically heated solid rectangular block with through service opening, fixed exterior z temperature, insulated exterior lateral sides, linear inner Robin heat exchange to same reference temperature. Constant illustrative material, no radiation, flow, transient or plant qualification.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native solid archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    x, y, z, mask, ids, vol = mesh(c)
    q2, _ = targets(
        dict(x_edges=x, y_edges=y, z_edges=z, active=mask, temperature_rise_k=np.zeros(len(vol)))
    )
    if np.asarray(pred).shape != (len(vol), 1) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete solid 3D cell query required")
    return diagnostics(c, np.asarray(pred[:, 0], float))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil steady 3D volumetrically heated solid with service opening",
        domain="stationary solid conduction",
        fields=FIELDS,
        field_scale=(60.0,),
        characteristic_length_m=0.15,
        tolerance=0.1,
        geometry_params={
            "width_m": (0.12, 0.18),
            "length_m": (0.10, 0.16),
            "thickness_m": (0.04, 0.06),
            "opening_fraction": (0.2, 0.4),
        },
        operating_params={
            "conductivity": (2.5, 5.5),
            "source_w_m3": (400000.0, 800000.0),
            "inner_h": (10.0, 60.0),
        },
        reference={
            "name": "Native conservative 3D solid FV",
            "implements": "solver",
            "provenance": "Actual active hexahedral mesh, illustrative source/material; exact solid volume and analytic no-opening slab control. No plant qualification.",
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
    c = SolidHeatConfig()
    cases = {f"opening_{n}": replace(c, n=n) for n in (2, 4, 6, 8)}
    cases.update({f"slab_{n}": replace(c, n=n, opening=False) for n in (2, 4, 6, 8)})
    cases.update(
        {
            "insulated_opening": replace(c, inner_h=0, n=6),
            "stronger_exchange": replace(c, inner_h=70, n=6),
            "larger_opening": replace(c, opening_fraction=0.4, n=6),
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
    changes = {}
    for metric in ("peak_rise_k", "mean_rise_k", "opening_wall_w"):
        a, b = res["opening_6"][metric], res["opening_8"][metric]
        change = abs(a - b) / max(abs(b), 1e-12)
        changes[metric] = {"relative_change": change, "limit": 0.05, "pass": bool(change <= 0.05)}
    orders = [
        float(
            np.log(res[f"slab_{a}"]["slab_relative_l2"] / res[f"slab_{b}"]["slab_relative_l2"])
            / np.log(b / a)
        )
        for a, b in ((2, 4), (4, 6), (6, 8))
    ]
    d = dict(
        cases=res,
        finest_mesh_change=changes,
        slab_observed_orders=orders,
        scope="Steady native 3D active-cell finite volumes; no time integration. No-opening exact uniform volumetric slab is separate control. Finest changes not field validation.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
