"""Civil transient stepped solid grouped LPM with integrated heat checking."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_stepped_transient_solid import (
    TransientSolidConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_stepped_transient_solid"
FIELDS = {
    "final_temperature_rise_k": "K",
    "integrated_temperature_rise_k_s": "K s",
    "peak_temperature_rise_k": "K",
}
ALIASES = ("pde:transient_heat_3d",)
LIMITS = {
    "volume_relative": 1e-12,
    "source_volume_relative": 1e-12,
    "local_energy_relative": 1e-9,
    "global_energy_relative": 1e-9,
    "step_energy_relative": 1e-9,
    "negativity_relative": 1e-12,
    "peak_order_relative": 1e-12,
    "integral_bound_relative": 1e-12,
}


def config_for(g, o):
    return TransientSolidConfig(**g, **o)


def geometry(c):
    x, y, z, mask, ids, vol, heat = mesh(c)
    edges = (x, y, z)
    centers = [(a[1:] + a[:-1]) / 2 for a in edges]
    pts = []
    normals = []
    for coord in np.argwhere(mask):
        for axis in range(3):
            for sign in (-1, 1):
                nb = coord.copy()
                nb[axis] += sign
                if 0 <= nb[axis] < mask.shape[axis] and mask[tuple(nb)]:
                    continue
                p = [centers[k][coord[k]] for k in range(3)]
                p[axis] = edges[axis][coord[axis] + (sign == 1)]
                n = np.zeros(3)
                n[axis] = sign
                pts.append(p)
                normals.append(n)
    return np.asarray(pts), np.asarray(normals)


def targets(r):
    edges = [r[k] for k in ("x_edges", "y_edges", "z_edges")]
    coords = np.meshgrid(*[(a[1:] + a[:-1]) / 2 for a in edges], indexing="ij")
    return np.column_stack([v[r["active"]] for v in coords]), np.column_stack(
        [r["history_k"][-1], r["integral_k_s"], r["peak_k"]]
    )


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native transient solid {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    x, ye, z = [r[k] for k in ("x_edges", "y_edges", "z_edges")]
    xx, yy, zz = np.meshgrid(x, ye, z, indexing="ij")
    nodes = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    ids = np.arange(xx.size).reshape(xx.shape)
    cells = np.argwhere(r["active"])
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
    used, idx = np.unique(hexa, return_inverse=True)
    hexa = idx.reshape(hexa.shape)
    nodes = nodes[used]
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        mesh_nodes_m=nodes,
        hexahedra=hexa,
        heated_cells=r["heated"],
    )
    dims = np.array([c.width_m, c.length_m, c.height_m]) * 1000
    if c.mode == "step":
        scad = f"// mm; exact solid step geometry\nunion() {{ cube([{dims[0]}, {dims[1]}, {dims[2] * c.step_fraction}]); cube([{dims[0] * c.shoulder_fraction}, {dims[1]}, {dims[2]}]); }}\n"
    else:
        scad = f"// mm; independent cuboid control\ncube({dims.tolist()});\n"
    (folder / "geometry.scad").write_text(scad)
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native 3D transient backward-Euler FV\n" + json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native sparse 3D active hexahedral FV, backward Euler, volume heat pulse aligned in time, exterior linear Robin exchange",
                configuration=asdict(c),
                diagnostics=d,
                scope="Civil stationary stepped solid thermal test block, localized volumetric source pulse then cooldown. Constant illustrative properties. Real 3D active mesh and exact CAD. No radiation, contact, flow, field calibration, rating or optimization. Final/peak/time-integral fields only; full native history archived, no learned trajectory.",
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
            raise ValueError("Native transient solid archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    x, y, z, mask, ids, vol, heat = mesh(c)
    v = np.zeros(len(vol))
    q2, _ = targets(
        dict(
            x_edges=x,
            y_edges=y,
            z_edges=z,
            active=mask,
            history_k=v[None, :],
            integral_k_s=v,
            peak_k=v,
        )
    )
    if np.asarray(pred).shape != (len(vol), 3) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete transient solid cell query required")
    a = np.asarray(pred, float)
    return diagnostics(c, a[:, 0], a[:, 1], a[:, 2])


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil stepped solid transient volumetric heating and cooldown",
        domain="stationary industrial thermal conduction",
        fields=FIELDS,
        field_scale=(30.0, 2500.0, 30.0),
        characteristic_length_m=0.15,
        tolerance=0.1,
        geometry_params={
            "width_m": (0.13, 0.18),
            "length_m": (0.11, 0.16),
            "height_m": (0.05, 0.075),
            "shoulder_fraction": (0.48, 0.68),
            "step_fraction": (0.4, 0.6),
        },
        operating_params={
            "conductivity": (2.5, 6.0),
            "heat_capacity_j_m3_k": (1.8e6, 2.8e6),
            "source_w_m3": (400000.0, 850000.0),
            "h_w_m2_k": (15.0, 70.0),
            "duration_s": (85.0, 150.0),
            "pulse_fraction": (0.35, 0.65),
        },
        reference={
            "name": "Native conservative backward Euler 3D active-cell FV",
            "implements": "solver",
            "provenance": "Illustrative civil finite solid geometry and source, exact uniform and analytic slab controls, full energy ledger.",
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
    c = TransientSolidConfig()
    cases = {f"step_{n}": replace(c, n=n, steps_half=80) for n in (2, 4, 6, 8)}
    cases.update({f"time_{m}": replace(c, n=6, steps_half=m) for m in (20, 40, 80, 160)})
    cases.update(
        {f"slab_space_{n}": replace(c, mode="slab", n=n, steps_half=320) for n in (2, 4, 6, 8)}
    )
    cases.update(
        {f"slab_time_{m}": replace(c, mode="slab", n=4, steps_half=m) for m in (10, 20, 40, 80)}
    )
    cases.update(
        {
            "uniform": replace(c, mode="uniform"),
            "stronger_exchange": replace(c, h_w_m2_k=70, n=4),
            "longer_pulse": replace(c, pulse_fraction=0.65, n=4),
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
    for metric in ("peak_rise_k", "mean_final_rise_k", "mean_integral_k_s", "boundary_out_j"):
        a, b = res["step_6"][metric], res["step_8"][metric]
        delta = abs(a - b) / max(abs(b), 1e-12)
        changes["space." + metric] = {
            "relative_change": delta,
            "limit": 0.05,
            "pass": bool(delta <= 0.05),
        }
        a, b = res["time_80"][metric], res["time_160"][metric]
        delta = abs(a - b) / max(abs(b), 1e-12)
        changes["time." + metric] = {
            "relative_change": delta,
            "limit": 0.05,
            "pass": bool(delta <= 0.05),
        }
    space_order = [
        float(
            np.log(
                res[f"slab_space_{a}"]["space_only_relative_l2"]
                / res[f"slab_space_{b}"]["space_only_relative_l2"]
            )
            / np.log(b / a)
        )
        for a, b in ((2, 4), (4, 6), (6, 8))
    ]
    time_order = [
        float(
            np.log2(
                res[f"slab_time_{m}"]["semidiscrete_relative_l2"]
                / res[f"slab_time_{2 * m}"]["semidiscrete_relative_l2"]
            )
        )
        for m in (10, 20, 40)
    ]
    d = dict(
        cases=res,
        finest_mesh_time_changes=changes,
        slab_space_orders=space_order,
        slab_time_orders=time_order,
        scope="Actual transient native 3D FV. Independent slab separation and discrete eigenvalue distinguish spatial/temporal error. All failed sensitivity checks retained.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
