"""Independent countercurrent water CHT laboratory LPM, native annular FV."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.countercurrent_axisymmetric_cht import (
    LIMITATIONS,
    CHTConfig,
    audit,
    axes,
    local_ledger,
    manufactured_conduction,
    mesh,
    solve,
)

CASE_NAME = "countercurrent_axisymmetric_cht"
FIELDS = {"final_temperature_rise_k": "K", "previous_temperature_rise_k": "K"}
RELATED = ("lpm:exchanger_double_pipe_refined", "lpm:exchanger_cht", "design_flow:double_pipe")
LIMITS = {
    "mass_relative": 1e-12,
    "volume_relative": 1e-12,
    "local_energy_relative": 1e-7,
    "regional_energy_relative": 1e-7,
    "global_energy_relative": 1e-7,
    "temperature_bound_k": 1e-7,
}


def config_for(g, o):
    return CHTConfig(**g, **o)


def geometry(c):
    r, z = axes(c)
    theta = np.arange(32) * 2 * np.pi / 32
    pts = []
    norm = []
    faces = []
    groups = []
    for group, i in enumerate((c.nr_hot, c.nr_hot + c.nr_wall, len(r) - 1)):
        start = len(pts)
        for zz in z:
            pts.extend(
                np.column_stack([r[i] * np.cos(theta), r[i] * np.sin(theta), np.full(32, zz)])
            )
            norm.extend(np.column_stack([np.cos(theta), np.sin(theta), np.zeros(32)]))
            groups.extend([group] * 32)
        for j in range(len(z) - 1):
            for k in range(32):
                a = start + j * 32 + k
                b = start + j * 32 + (k + 1) % 32
                faces.extend([(a, b, b + 32), (a, b + 32, a + 32)])
    # Actual annular end faces; outer surfaces carry thermal interface geometry.
    for j, zz in enumerate((z[0], z[-1])):
        start = len(pts)
        for rad in r:
            pts.extend(np.column_stack([rad * np.cos(theta), rad * np.sin(theta), np.full(32, zz)]))
            norm.extend(np.tile([0, 0, 2 * j - 1], (32, 1)))
            groups.extend([3 + j] * 32)
        for i in range(len(r) - 1):
            for k in range(32):
                a = start + i * 32 + k
                b = start + i * 32 + (k + 1) % 32
                # centre fan has one triangle per sector, no degenerate zero-radius tri
                if i:
                    row = (a, b, b + 32)
                    faces.append(row[::-1] if j else row)
                row = (a, b + 32, a + 32)
                faces.append(row[::-1] if j else row)
    return np.asarray(pts), np.asarray(norm), np.asarray(faces), np.asarray(groups)


def targets(c, r):
    t = r["temperature_k"]
    return r["query_m"], np.column_stack(
        [(t[-1] - c.cold_inlet_k).ravel(), (t[-2] - c.cold_inlet_k).ravel()]
    )


def native_check(d):
    for k, v in LIMITS.items():
        if not np.isfinite(d[k]) or d[k] > v:
            raise ValueError(f"Native CHT gate {k}={d[k]} exceeds {v}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, f, groups = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, target=y)
    rf, zf = axes(c)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        surface_triangles=f,
        vertices_m=p,
        groups=groups,
        r_faces_m=rf,
        z_faces_m=zf,
        query_m=q,
    )
    (folder / "surface.obj").write_text(
        "# Revolved fitted annular reference surfaces, metres; no 3D flow solve\n"
        + "".join(f"v {a:.16g} {b:.16g} {d0:.16g}\n" for a, b, d0 in p)
        + "".join("f " + " ".join(str(i + 1) for i in row) + "\n" for row in f)
    )
    a, b, R = rf[c.nr_hot], rf[c.nr_hot + c.nr_wall], rf[-1]
    (folder / "geometry.scad").write_text(
        "// mm, actual three concentric radial domains, not pressure rated\n"
        + f"$fn=64; L={c.length_m * 1000};\n"
        + f'color("red") cylinder(r={1000 * a},h=L);\n'
        + f'color("silver") difference(){{cylinder(r={1000 * b},h=L);cylinder(r={1000 * a},h=L);}}\n'
        + f'color("blue") difference(){{cylinder(r={1000 * R},h=L);cylinder(r={1000 * b},h=L);}}\n'
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Independent fitted annular native implicit FV conjugate thermal reference\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="SciPy sparse LU annular FV backward Euler, analytic mass-normalized prescribed profiles",
                configuration=asdict(c),
                diagnostics=d,
                scope=LIMITATIONS,
                licence="Apache-2.0",
                related_legacy=RELATED,
                query_semantics="Actual r,0,z meridian cell centres, temperature rise over cold inlet at final and immediately preceding time. Revolved display surface, not full 3D native CFD.",
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p[::8], n[::8], q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k != "target"}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native CHT archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    m = mesh(c)
    p = np.asarray(pred, float)
    if p.shape != (len(m["query_m"]), 2) or not np.allclose(q, m["query_m"], rtol=1e-6, atol=1e-9):
        raise ValueError("Complete ordered pair of actual meridian snapshots required")
    now = p[:, 0].reshape(m["volume_m3"].shape) + c.cold_inlet_k
    prev = p[:, 1].reshape(now.shape) + c.cold_inlet_k
    err, fr, fz, s, net = local_ledger(c, m, prev, now)
    return dict(
        temperature_bound_k=max(
            0.0, float(np.max(p) - (c.hot_inlet_k - c.cold_inlet_k)), float(-np.min(p))
        ),
        local_energy_relative=err,
        global_energy_relative=abs(float(s.sum() - net.sum()))
        / max(abs(float(s.sum())), abs(float(net.sum())), 1.0),
        regional_energy_relative=max(
            abs(float((s - net)[m["region"] == j].sum()))
            / max(
                float(np.abs(s[m["region"] == j]).sum() + np.abs(net[m["region"] == j]).sum()), 1.0
            )
            for j in range(3)
        ),
    )


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Independent axisymmetric water countercurrent CHT reference",
        domain="civil stationary water heat exchanger",
        fields=FIELDS,
        field_scale=(32.0, 32.0),
        characteristic_length_m=0.55,
        tolerance=0.1,
        geometry_params={
            "inner_radius_m": (0.018, 0.025),
            "wall_thickness_m": (0.002, 0.004),
            "cold_gap_m": (0.012, 0.02),
            "length_m": (0.45, 0.65),
        },
        operating_params={
            "hot_mass_kg_s": (0.008, 0.012),
            "cold_mass_kg_s": (0.01, 0.016),
            "hot_inlet_k": (318.0, 333.0),
            "cold_inlet_k": (288.0, 300.0),
            "wall_conductivity_w_m_k": (12.0, 20.0),
        },
        reference={
            "name": "Independent native annular conservative CHT thermal FV",
            "implements": "solver",
            "provenance": LIMITATIONS,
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
    c = CHTConfig()
    configurations = {
        f"grid_{n}": replace(c, nr_hot=n, nr_wall=n // 2, nr_cold=n, nz=4 * n, steps=320)
        for n in (4, 8, 16, 32)
    }
    configurations.update({f"time_{n}": replace(c, steps=n) for n in (40, 80, 160, 320)})
    records = {}
    for label, conf in configurations.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf, screen=False)
        d = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        records[label] = {
            "config": asdict(conf),
            "metrics": d,
            "manufactured_l2": manufactured_conduction(conf),
        }
    metrics = (
        "hot_advective_loss_w",
        "cold_advective_gain_w",
        "hot_wall_heat_j",
        "wall_cold_heat_j",
    )
    checks = {}
    for name, coarse, fine in (("space", "grid_16", "grid_32"), ("time", "time_160", "time_320")):
        for k in metrics:
            a = records[coarse]["metrics"][k]
            b = records[fine]["metrics"][k]
            err = abs(a - b) / max(abs(b), 1.0)
            checks[name + "." + k] = {"relative_change": err, "limit": 0.05, "passed": err <= 0.05}
    result = {"records": records, "checks": checks, "scope": LIMITATIONS}
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
