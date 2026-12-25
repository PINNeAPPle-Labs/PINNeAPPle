"""Independent civil unthreaded drilling-component static thermal-free elasticity."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_drill_joint_static import (
    LIMITATIONS,
    CivilDrillJointConfig,
    audit,
    diagnostics,
    mesh,
    operators,
    profile,
    recovery,
    solve,
)

CASE_NAME = "civil_drill_joint_static"
FIELDS = {"radial_displacement_m": "m", "axial_displacement_m": "m", "axial_stress_pa": "Pa"}
ALIASES = ("lpm:drill_tool_joint", "lpm:drill_pipe")
LIMITS = {
    "volume_relative": 1e-9,
    "applied_force_relative": 1e-9,
    "axial_force_relative": 1e-8,
    "free_weak_relative": 1e-8,
    "energy_relative": 1e-8,
    "constraint_relative": 1e-10,
    "constitutive_relative": 1e-9,
    "max_strain": 0.005,
}


def config_for(g, o):
    return CivilDrillJointConfig(**g, **o)


def outline(c):
    p, _ = mesh(c)
    ids = np.arange(len(p)).reshape(c.nr + 1, c.nz + 1)
    return p[np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]]


def geometry(c):
    r = outline(c)
    t = np.arange(32) * 2 * np.pi / 32
    cs = np.cos(t)
    sn = np.sin(t)
    p = []
    normals = []
    faces = []
    edges = np.roll(r, -1, axis=0) - r
    en = np.column_stack([edges[:, 1], -edges[:, 0]])
    en /= np.linalg.norm(en, axis=1)[:, None]
    n = en + np.roll(en, 1, axis=0)
    n /= np.linalg.norm(n, axis=1)[:, None]
    for i, (rad, z) in enumerate(r):
        p.extend(np.column_stack([rad * cs, rad * sn, np.full(32, z)]))
        normals.extend(np.column_stack([n[i, 0] * cs, n[i, 0] * sn, np.full(32, n[i, 1])]))
        ni = (i + 1) % len(r)
        for j in range(32):
            k = (j + 1) % 32
            faces.extend(
                [(i * 32 + j, i * 32 + k, ni * 32 + k), (i * 32 + j, ni * 32 + k, ni * 32 + j)]
            )
    return np.asarray(p), np.asarray(normals), np.asarray(faces)


def targets(r):
    p = r["nodes_rz_m"]
    return np.column_stack([p[:, 0], np.zeros(len(p)), p[:, 1]]), np.column_stack(
        [r["displacement_m"], r["nodal_stress_pa"][:, 1]]
    )


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native civilian static component {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, f = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        vertices_m=p,
        surface_triangles=f,
        meridian_nodes_m=q,
        meridian_quads=r["elements"],
    )
    points = ",".join(f"[{a * 1000:.12g},{b * 1000:.12g}]" for a, b in outline(c))
    (folder / "geometry.scad").write_text(
        "// mm; exact discretized unthreaded meridian, CAD revolved context\nrotate_extrude($fn=32) polygon(points=["
        + points
        + "]);\n"
    )
    (folder / "surface.obj").write_text(
        "# Actual axisymmetric meridian-derived faceted surface in metres\n"
        + "".join(f"v {a:.16g} {b:.16g} {d0:.16g}\n" for a, b, d0 in p)
        + "".join("f " + " ".join(str(i + 1) for i in row) + "\n" for row in f)
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Independent civilian static axisymmetric FE component\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native sparse axisymmetric 3x3 Gauss Q4, true 2pi*r, independent force/energy/constitutive checks",
                configuration=asdict(c),
                diagnostics=d,
                scope=LIMITATIONS,
                licence="Apache-2.0",
                aliases=ALIASES,
                query_semantics="Actual r,0,z meridian nodal displacement and volume-weighted Gauss-average axial stress recovery; not exact local peak stress or full 3D volumetric prediction. Original drill_tool_joint geometry/CCX and drill_pipe smooth case remain unchanged.",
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
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-9)
        ):
            raise ValueError("Native civilian static joint archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    p, _ = mesh(c)
    q2 = np.column_stack([p[:, 0], np.zeros(len(p)), p[:, 1]])
    if np.asarray(pred).shape != (len(p), 3) or not np.allclose(q, q2, rtol=1e-6, atol=1e-9):
        raise ValueError("Complete civilian static meridian field required")
    a = np.asarray(pred, float)
    d = diagnostics(c, a[:, :2])
    _, _, s = recovery(c, operators(c), a[:, :2])
    d["stress_consistency_relative"] = float(
        np.linalg.norm(a[:, 2] - s[:, 1]) / max(np.linalg.norm(s[:, 1]), 1e-12)
    )
    return d


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Independent ordinary civilian drilling component static axial elastic reference",
        domain="civil unpressurized material laboratory elasticity",
        fields=FIELDS,
        field_scale=(3e-6, 2e-5, 8e6),
        characteristic_length_m=0.55,
        tolerance=0.1,
        geometry_params={
            "length_m": (0.45, 0.65),
            "inner_radius_m": (0.035, 0.042),
            "outer_radius_m": (0.055, 0.065),
            "upset_ratio": (1.2, 1.4),
        },
        operating_params={
            "young_modulus_pa": (195e9, 215e9),
            "poisson_ratio": (0.25, 0.32),
            "axial_force_n": (25000.0, 55000.0),
        },
        reference={
            "name": "Independent native axisymmetric Q4 civil static elastic component",
            "implements": "solver",
            "provenance": LIMITATIONS + " Original CCX campaign remains separate.",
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
    c = CivilDrillJointConfig()
    cases = {
        f"grid_{nr}_{ns}": replace(c, nr=nr, axial_subdiv=ns)
        for nr, ns in ((4, 2), (6, 4), (10, 6), (14, 10), (20, 16))
    }
    cases.update(
        {
            "smooth": replace(c, upset_ratio=1.0),
            "zero": replace(c, axial_force_n=0.0),
            "lower_axial_load": replace(c, axial_force_n=25000.0),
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
    for key in ("elastic_energy_j", "top_mean_displacement_m", "peak_gauss_stress_pa", "volume_m3"):
        a, b = res["grid_14_10"][key], res["grid_20_16"][key]
        v = abs(a - b) / max(abs(b), 1e-20)
        changes[key] = {"relative_change": v, "limit": 0.05, "pass": bool(v <= 0.05)}
    d = dict(
        cases=res,
        finest_changes=changes,
        scope=LIMITATIONS
        + " Sharp idealized taper corners can be locally mesh-sensitive; no corner strength/rating.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d


def compare_ccx(folder):
    """Independent low-load 3D comparator on same unthreaded geometry.

    Uses tangential-only rigid mode anchors consistent with axisymmetry,
    not the original campaign's radially restrained anchor.
    """
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    from .industrial_geometry import revolve_profile

    c = CivilDrillJointConfig(nr=6, axial_subdiv=4)
    z, ro = profile(c)
    sectors = 32
    m, tags = revolve_profile(
        z, np.full(len(z), c.inner_radius_m), ro, sectors=sectors, radial=c.nr
    )
    p = m.nodes
    load = np.zeros_like(p)
    support = np.zeros_like(p, bool)
    top = m.surface_faces[tags == "top"]
    area = np.array(
        [
            0.5
            * (
                np.linalg.norm(np.cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]]))
                + np.linalg.norm(np.cross(p[f[2]] - p[f[0]], p[f[3]] - p[f[0]]))
            )
            for f in top
        ]
    )
    for f, A in zip(top, area, strict=True):
        load[f, 2] += c.axial_force_n * A / (4 * area.sum())
    base = np.unique(m.surface_faces[tags == "bottom"])
    support[base, 2] = True
    # Tangential restraints at cardinal outer nodes, radial contraction free.
    a = base[np.argmax(p[base, 0])]
    b = base[np.argmin(p[base, 0])]
    d = base[np.argmax(p[base, 1])]
    support[a, 1] = True
    support[b, 1] = True
    support[d, 0] = True
    lines = ["*HEADING", "Ordinary civilian unpressurized static component comparison", "*NODE"]
    lines.extend(
        f"{i + 1}, " + ", ".join(format(0.0 if abs(v) < 1e-14 else v, ".12g") for v in pt)
        for i, pt in enumerate(p)
    )
    lines.append("*ELEMENT, TYPE=C3D8, ELSET=DOMAIN")
    lines.extend(f"{i + 1}, " + ", ".join(str(j + 1) for j in row) for i, row in enumerate(m.cells))
    lines += [
        "*MATERIAL, NAME=STEEL",
        "*ELASTIC",
        f"{c.young_modulus_pa:.12g}, {c.poisson_ratio:.12g}",
        "*SOLID SECTION, ELSET=DOMAIN, MATERIAL=STEEL",
        "*BOUNDARY",
    ]
    lines.extend(f"{i + 1}, {j + 1}, {j + 1}, 0" for i, j in zip(*np.where(support), strict=True))
    lines += ["*STEP", "*STATIC", "*CLOAD"]
    lines.extend(
        f"{i + 1}, {j + 1}, {load[i, j]:.12g}" for i, j in zip(*np.where(load != 0), strict=True)
    )
    lines += ["*NODE FILE", "U, RF", "*EL FILE", "S", "*END STEP"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    result = run_native_case(
        NativeCase("\n".join(lines) + "\n", "SI", required_fields=("DISP", "STRESS", "FORC")),
        folder / "ccx",
        timeout=120.0,
    )
    ids = np.arange(1, len(p) + 1)
    lookup = {int(v): i for i, v in enumerate(result.frd.node_ids)}
    if set(lookup) != set(ids):
        raise ValueError("CCX civil comparator node identity")
    xyz = result.frd.coordinates[[lookup[i] for i in ids]]
    if not np.allclose(xyz, p, rtol=8e-6, atol=1e-8):
        raise ValueError("CCX civil comparator mesh coordinate mismatch")
    if {tuple(sorted(e.node_ids)) for e in result.frd.elements} != {
        tuple(sorted(row + 1)) for row in m.cells
    }:
        raise ValueError("CCX civil comparator connectivity mismatch")

    def field(name, components):
        f = result.field(name)
        return f.aligned(ids)[:, [f.components.index(k) for k in components]]

    u = field("DISP", ("D1", "D2", "D3"))
    stress = field("STRESS", ("SZZ",))[:, 0]
    forces = field("FORC", ("F1", "F2", "F3"))
    reaction = np.where(support, forces - load, 0)
    balance = float(np.linalg.norm(load.sum(0) + reaction.sum(0)) / c.axial_force_n)
    radius = np.linalg.norm(p[:, :2], axis=1)
    ur = np.sum(u[:, :2] * p[:, :2], axis=1) / radius
    urz = np.column_stack([ur, u[:, 2]]).reshape(c.nz + 1, c.nr + 1, sectors, 2)
    sz = stress.reshape(c.nz + 1, c.nr + 1, sectors)
    ref = solve(c)
    axis = ref["displacement_m"].reshape(c.nr + 1, c.nz + 1, 2).transpose(1, 0, 2)
    asz = ref["nodal_stress_pa"][:, 1].reshape(c.nr + 1, c.nz + 1).T

    def err(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-20))

    d = dict(
        configuration=asdict(c),
        solver=result.manifest["solver_version"],
        cells=len(m.cells),
        nodes=len(p),
        force_relative=balance,
        azimuth_mean_displacement_l2=err(urz.mean(axis=2), axis),
        azimuth_mean_axial_stress_l2=err(sz.mean(axis=2), asz),
        azimuth_spread_displacement_l2=err(
            urz, np.broadcast_to(urz.mean(axis=2)[:, :, None, :], urz.shape)
        ),
        axisym_nodes=len(ref["nodes_rz_m"]),
        scope="Same unthreaded civil profile, axial force and compatible tangential-only anchor, independent 3D faceted C3D8 comparator; no original anchor equivalence, strength/rating.",
    )
    m.export(folder)
    np.savez_compressed(
        folder / "comparison_fields.npz",
        query_m=xyz,
        displacement_m=u,
        stress_zz_pa=stress,
        applied_load_n=load,
        reaction_n=reaction,
        axisym_displacement=axis,
        axisym_stress_zz_pa=asz,
        native_azimuth_means=urz.mean(axis=2),
        native_mean_stress=sz.mean(axis=2),
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
