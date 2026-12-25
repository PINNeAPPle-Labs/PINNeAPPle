"""Ordinary terrestrial nonpressurized warm-water sensible storage campaign."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_warm_water_storage import (
    WaterStorageConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_warm_water_storage"
FIELDS = {"final_temperature_rise_k": "K", "integrated_temperature_rise_k_s": "K s"}
# No mapping to the previously measured aerospace-named ground jacket.
LIMITS = {
    "volume_relative": 1e-12,
    "local_energy_relative": 1e-9,
    "global_energy_relative": 1e-9,
    "water_energy_relative": 1e-9,
    "insulation_energy_relative": 1e-9,
    "step_energy_relative": 1e-9,
    "bounds_relative": 1e-12,
}


def config_for(g, o):
    return WaterStorageConfig(**g, **o)


def geometry(c):
    t = np.arange(32) * 2 * np.pi / 32
    cs = np.cos(t)
    sn = np.sin(t)
    p = []
    normals = []
    for rad, sign in ((c.radius_m, -1), (c.radius_m + c.insulation_m, 1)):
        for z in np.linspace(0, c.height_m, 13):
            p.extend(np.column_stack([rad * cs, rad * sn, np.full(len(t), z)]))
            normals.extend(np.column_stack([sign * cs, sign * sn, np.zeros(len(t))]))
    return np.asarray(p), np.asarray(normals)


def targets(r):
    rr, zz = np.meshgrid(r["r_query"], (r["z_edges"][1:] + r["z_edges"][:-1]) / 2, indexing="ij")
    return np.column_stack([rr.ravel(), np.zeros(rr.size), zz.ravel()]), np.column_stack(
        [r["history_rise_k"][-1], r["integral_k_s"]]
    )


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native warm-water storage {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    rr, zz = np.meshgrid(r["r_edges"], r["z_edges"], indexing="ij")
    nodes = np.column_stack([rr.ravel(), np.zeros(rr.size), zz.ravel()])
    ids = np.arange(rr.size).reshape(rr.shape)
    quads = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], axis=-1).reshape(
        -1, 4
    )
    kinds = np.r_[np.zeros(c.nz, int), np.ones(c.nr * c.nz, int)]
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        meridian_nodes_m=nodes,
        quads=quads,
        cell_kind=kinds,
    )
    (folder / "geometry.scad").write_text(
        f'// mm; ordinary water volume and insulation context; not pressure vessel CAD\n$fn=96; color("skyblue") cylinder(h={c.height_m * 1000},r={c.radius_m * 1000}); color("tan") difference() {{ cylinder(h={c.height_m * 1000},r={(c.radius_m + c.insulation_m) * 1000}); translate([0,0,-1]) cylinder(h={c.height_m * 1000 + 2},r={c.radius_m * 1000}); }}\n'
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Ordinary warm-water sensible storage passive thermal FV\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native axisymmetric r-z annular FV insulation, radial-lumped axial water bins, backward Euler, linear films and effective axial end losses",
                configuration=asdict(c),
                diagnostics=d,
                scope="Ordinary stationary terrestrial nonpressurized warm-water sensible heat storage passive cooldown, illustrative constant thermal properties and radially lumped water bins, no resolved buoyancy or circulation, pressure/structure, aerospace, propellant, cryogenics, high energy, rating or optimization. Existing aerospace-named inert jacket is separate and not mapped.",
                licence="Apache-2.0",
                query_semantics="Water bin r=0 represents full cross-section volume average, not point value; insulation r-z shell cell averages. Final and right-endpoint thermal time integral, full native history archived; no learned trajectory.",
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
            raise ValueError("Native warm-water storage archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    r, z, rc, vol, M = mesh(c)
    rr, zz = np.meshgrid(rc, (z[1:] + z[:-1]) / 2, indexing="ij")
    q2 = np.column_stack([rr.ravel(), np.zeros(rr.size), zz.ravel()])
    if np.asarray(pred).shape != (rr.size, 2) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete water and insulation volume query required")
    a = np.asarray(pred, float)
    return diagnostics(c, a[:, 0], a[:, 1])


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Ordinary terrestrial nonpressurized warm-water sensible storage passive thermal cooldown",
        domain="civil stationary thermal storage",
        fields=FIELDS,
        field_scale=(35.0, 3e5),
        characteristic_length_m=1.5,
        tolerance=0.1,
        geometry_params={
            "radius_m": (0.35, 0.55),
            "height_m": (1.05, 1.55),
            "insulation_m": (0.055, 0.12),
        },
        operating_params={
            "conductivity_w_m_k": (0.035, 0.06),
            "insulation_capacity_j_m3_k": (45000.0, 95000.0),
            "inner_h_w_m2_k": (20.0, 60.0),
            "outer_h_w_m2_k": (5.0, 15.0),
            "end_u_w_m2_k": (0.2, 0.6),
            "bottom_rise_k": (18.0, 24.0),
            "top_delta_k": (8.0, 16.0),
            "duration_s": (7200.0, 21600.0),
        },
        reference={
            "name": "Native conservative water-bin + insulation r-z FV storage",
            "implements": "solver",
            "provenance": "Ordinary terrestrial warm-water passive cooldown; illustrative material/film constants, exact axisymmetric volumes, independent two-capacity matrix exponential control.",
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
    c = WaterStorageConfig()
    cases = {
        f"grid_{nr}_{nz}": replace(c, nr=nr, nz=nz, steps=320)
        for nr, nz in ((2, 4), (4, 8), (6, 12), (8, 24), (12, 36))
    }
    cases.update({f"time_{m}": replace(c, nr=8, nz=24, steps=m) for m in (20, 40, 80, 160, 320)})
    cases.update(
        {
            f"two_node_{m}": replace(c, nr=1, nz=1, steps=m, top_delta_k=0.0)
            for m in (20, 40, 80, 160, 320)
        }
    )
    cases.update(
        {
            "uniform_adiabatic": replace(
                c,
                top_delta_k=0.0,
                insulation_initial_rise_k=c.bottom_rise_k,
                outer_h_w_m2_k=0.0,
                end_u_w_m2_k=0.0,
            ),
            "no_ambient": replace(c, outer_h_w_m2_k=0.0, end_u_w_m2_k=0.0),
            "longer_passive": replace(c, duration_s=21600.0),
            "different_insulation": replace(c, conductivity_w_m_k=0.06),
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
    for metric in (
        "mean_water_rise_k",
        "mean_insulation_rise_k",
        "ambient_loss_j",
        "water_top_bottom_difference_k",
    ):
        a, b = res["grid_8_24"][metric], res["grid_12_36"][metric]
        v = abs(a - b) / max(abs(b), 1e-12)
        changes["space." + metric] = {"relative_change": v, "limit": 0.05, "pass": bool(v <= 0.05)}
        a, b = res["time_160"][metric], res["time_320"][metric]
        v = abs(a - b) / max(abs(b), 1e-12)
        changes["time." + metric] = {"relative_change": v, "limit": 0.05, "pass": bool(v <= 0.05)}
    orders = [
        float(
            np.log2(
                res[f"two_node_{m}"]["two_node_relative_l2"]
                / res[f"two_node_{2 * m}"]["two_node_relative_l2"]
            )
        )
        for m in (20, 40, 80, 160)
    ]
    d = dict(
        cases=res,
        finest_mesh_time_changes=changes,
        two_node_time_orders=orders,
        scope="Ordinary terrestrial unpressurized sensible warm-water storage; numerical convergence and exact two-capacity matrix exponential; no field qualification, fluid dynamics or operational mapping.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
