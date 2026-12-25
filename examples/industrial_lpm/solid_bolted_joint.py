"""Native solid-bolt joint LPM, initial geometry only."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.external_solvers.calculix.contact.solid_bolted_joint import (
    DATUM_K,
    LIMITATIONS,
    SolidBoltConfig,
    exterior,
    geometry,
    parse_section_history,
    run,
)

CASE_NAME = "civil_solid_bolted_joint"
FIELDS = {
    "preload_contact_pressure_pa": "Pa",
    "final_contact_pressure_pa": "Pa",
    "relative_slip_x_m": "m",
    "plate_sigma_zz_pa": "Pa",
}


def config_for(g, o):
    return SolidBoltConfig(**g, **o)


def query_ids(c):
    xyz, conn, mat, surfaces, sets, weights = geometry(c)
    low = np.array(sorted(weights["PLATE_LOW"]), int)
    up = np.array(sorted(weights["PLATE_UP"]), int)
    # Initial plate meshes are conforming at interface, but node ordering need not match.
    lookup = {tuple(np.round(xyz[k - 1], 12)): k for k in low}
    lower = np.array([lookup[tuple(np.round(xyz[k - 1], 12))] for k in up], int)
    return up, lower


def _frames(frd, name, times):
    fs = [f for f in frd.fields if f.name == name]
    indexes = []
    for time in times:
        matches = [f for f in fs if np.isclose(f.abscissa, time, rtol=1e-6, atol=1e-7)]
        if len(matches) != 1:
            raise ValueError(f"Missing/duplicate {name} native frame at {time}")
        indexes.append(matches[0])
    return indexes


def extract(c, frd, data):
    xyz, conn, mat, surfaces, sets, weights = geometry(c)
    ids = np.arange(1, len(xyz) + 1)
    expected = xyz
    lookup = {int(i): n for n, i in enumerate(frd.node_ids)}
    if not all(i in lookup for i in ids):
        raise ValueError("Missing physical initial node IDs in CalculiX output")
    if not np.allclose(frd.coordinates[[lookup[i] for i in ids]], expected, rtol=8e-6, atol=1e-8):
        raise ValueError("Native initial physical geometry mismatch")
    # CCX duplicates nodes at the explicit pretension cut; retain raw FRD
    # including generated IDs, but do not treat the extra nodes as input geometry.
    t, groups = parse_section_history(data)
    up, low = query_ids(c)
    u = np.stack([f.aligned(ids) for f in _frames(frd, "DISP", t)])
    force = np.stack([f.aligned(ids) for f in _frames(frd, "FORC", t)])
    peak = int(np.flatnonzero(np.isclose(t, 1.0))[0])
    cp = []
    masks = []
    for frame in _frames(frd, "CONTACT", (1.0, 2.0)):
        v = frame.aligned(up, require_complete=False)[:, frame.components.index("CPRESS")]
        mask = np.isfinite(v)
        if not mask.any():
            raise ValueError("No native plate-interface contact data")
        masks.append(mask)
        cp.append(np.where(mask, v, 0.0))
    last = _frames(frd, "STRESS", (2.0,))[0]
    stress = last.aligned(up)[:, last.components.index("SZZ")]
    return dict(
        time=t,
        preload_index=np.array(peak),
        displacement_m=u,
        nodal_force_n=force,
        preload_contact_pressure_pa=cp[0],
        final_contact_pressure_pa=cp[1],
        contact_reported=np.array(masks),
        relative_slip_x_m=u[-1, up - 1, 0] - u[-1, low - 1, 0],
        plate_sigma_zz_pa=stress,
        query_m=xyz[up - 1],
        query_ids=up,
        lower_ids=low,
        **{k.lower() + "_resultants": v for k, v in groups.items()},
    )


def targets(a):
    return np.column_stack([a[k] for k in FIELDS])


def audit(c, a):
    xyz, conn, mat, surfaces, sets, weights = geometry(c)
    up, low = query_ids(c)
    t = a["time"]
    u = a["displacement_m"]
    f = a["nodal_force_n"]
    p = int(a["preload_index"])
    if (
        not np.array_equal(a["query_ids"], up)
        or not np.array_equal(a["lower_ids"], low)
        or not np.array_equal(a["query_m"], xyz[up - 1])
        or not np.isclose(t[p], 1.0)
        or not np.isclose(t[-1], 2.0)
        or np.any(np.diff(t) <= 0)
        or u.shape != f.shape
        or u.shape != (len(t), len(xyz), 3)
        or not all(np.isfinite(v).all() for v in a.values())
    ):
        raise ValueError("Invalid native joint fields or timing")
    if not np.allclose(
        a["relative_slip_x_m"], u[-1, up - 1, 0] - u[-1, low - 1, 0], rtol=1e-12, atol=1e-12
    ):
        raise ValueError("Native relative displacement mismatch")
    if not np.allclose(u[:, np.array(sets["BASE"]) - 1], 0.0, atol=1e-11):
        raise ValueError("Native base fixity failure")
    pull = np.array(sets["PULL"]) - 1
    trajectory = np.maximum(t - 1, 0) * c.lateral_m
    if not np.allclose(u[:, pull, 0], trajectory[:, None], atol=1e-10, rtol=1e-4):
        raise ValueError("Native prescribed lateral motion failure")
    fl = a["plate_up_resultants"]
    lo = a["seat_low_resultants"]
    hi = a["seat_up_resultants"]
    shaft = a["shaft_check_resultants"]
    for v in (fl, lo, hi, shaft):
        if v.shape != (len(t), 15):
            raise ValueError("Native integrated contact/section shape mismatch")
    preload = c.preload_n * np.minimum(t, 1.0)
    normal = fl[:, 2]
    contact_force = np.stack((normal, lo[:, 2], -hi[:, 2]), axis=1)
    clamp = float(np.max(abs(contact_force - preload[:, None])) / c.preload_n)
    coulomb = float(
        np.max(np.maximum(fl[:, -1] - c.friction * abs(fl[:, -2]), 0.0))
        / max(c.friction * c.preload_n, 1.0)
    )
    axial_datum = -DATUM_K * u[:, sets["ANCHOR"][0] - 1, 2]
    # Global external x force from prescribed upper rim, base support and anchor.
    base = np.array(sets["BASE"]) - 1
    anchor = sets["ANCHOR"][0] - 1
    sum_x = f[:, base, 0].sum(1) + f[:, pull, 0].sum(1) + f[:, anchor, 0]
    pull_react = f[:, pull, 0].sum(1)
    horizontal = float(np.max(abs(sum_x)) / c.preload_n)
    upper_balance = float(np.max(abs(pull_react + fl[:, 0] + hi[:, 0])) / c.preload_n)
    shaft_error = float(abs(shaft[p, 2] - c.preload_n) / c.preload_n)
    # Contact integration gives exact solver resultant; extrapolated nodal
    # section stress sampling at shaft is discretization-sensitive.
    masks = a["contact_reported"]
    if masks.shape != (2, len(up)) or masks.dtype != np.bool_:
        raise ValueError("Native contact masks invalid")
    for j, key in enumerate(("preload_contact_pressure_pa", "final_contact_pressure_pa")):
        cp = a[key]
        if cp.shape != (len(up),) or cp.min() < -1e-6 or np.any(cp[~masks[j]] != 0):
            raise ValueError("Invalid nodal contact pressure")
    # Shank clearance: lateral motion is far below initial radial clearance;
    # this native model explicitly omits bearing contact.
    gap = c.hole_radius_m - c.shank_radius_m
    shift = float(np.max(np.linalg.norm(u[-1, up - 1, :2] - u[-1, low - 1, :2], axis=1)))
    if shift >= gap / 2:
        raise ValueError("Relative slip exceeds declared non-bearing domain")
    if (
        max(clamp, coulomb, horizontal, upper_balance) > 0.02
        or np.max(abs(axial_datum)) > 1e-3 * c.preload_n
    ):
        raise ValueError(
            f"Native force equilibrium lost: clamp={clamp}, friction={coulomb}, global={horizontal}, upper={upper_balance}"
        )
    area = float(shaft[p, -3])
    analytic_area = np.pi * c.shank_radius_m**2
    return {
        "clamp_relative": clamp,
        "coulomb_bound_relative": coulomb,
        "global_horizontal_relative": horizontal,
        "upper_horizontal_relative": upper_balance,
        "shaft_section_relative": shaft_error,
        "shaft_area_relative": abs(area / analytic_area - 1.0),
        "bolt_nominal_stress_pa": c.preload_n / analytic_area,
        "shaft_average_stress_pa": float(shaft[p, 2] / area),
        "shaft_force_n": float(shaft[p, 2]),
        "clamp_force_n": float(normal[p]),
        "final_clamp_n": float(normal[-1]),
        "final_friction_n": float(fl[-1, -1]),
        "analytic_fully_sliding_bound_n": c.friction * c.preload_n,
        "final_friction_bound_ratio": float(fl[-1, -1] / (c.friction * c.preload_n)),
        "final_pull_reaction_n": float(pull_react[-1]),
        "max_plate_slip_m": shift,
        "preload_contact_peak_pa": float(a["preload_contact_pressure_pa"].max()),
        "final_contact_peak_pa": float(a["final_contact_pressure_pa"].max()),
        "datum_max_n": float(np.max(abs(axial_datum))),
        "nodes": len(xyz),
        "wedge_elements": len(conn),
        "increments": len(t),
        "contact_reported": masks.sum(axis=1).tolist(),
    }


def simulate_native(g, o, folder, *, config=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o) if config is None else config
    r = run(c, folder / "ccx")
    a = extract(c, r.frd, (r.workdir / "job.dat").read_text())
    diag = audit(c, a)
    xyz, conn, mat, _, _, _ = geometry(c)
    points, normals, tri = exterior(xyz, conn)
    y = targets(a)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=points,
        normals=normals,
        vertices_m=xyz,
        surface_triangles=tri,
        wedge_cells=conn - 1,
        material_region=mat,
    )
    np.savez_compressed(folder / "native_fields.npz", **a, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native CalculiX solid pretension and face-to-face contact",
                "scope": LIMITATIONS,
                "configuration": asdict(c),
                "diagnostics": diag,
                "native_run": r.manifest,
                "contact_mask_semantics": "CPRESS sampled from native CONTACT; absent inactive contact rows explicitly zero-filled with mask retained.",
                "query_geometry": "Initial upper plate interface nodes, no deformed geometry or contact results as features",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return points, normals, a["query_m"], y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files if k != "target"}
        expected = targets(a)
        if (
            not np.array_equal(z["target"], expected)
            or not np.allclose(q, a["query_m"], rtol=1e-6, atol=1e-9)
            or not np.allclose(target, expected, rtol=1e-6, atol=1e-9)
        ):
            raise ValueError("Native joint target/query mismatch")
        return audit(c, a)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil solid-bolt annular plate contact",
        domain="civil stationary machine joints",
        fields=FIELDS,
        field_scale=(2e7, 2e7, 8e-6, 2e7),
        characteristic_length_m=0.03,
        tolerance=0.15,
        geometry_params={
            "plate_outer_radius_m": (0.015, 0.017),
            "hole_radius_m": (0.0043, 0.0046),
            "shank_radius_m": (0.0039, 0.0041),
            "head_radius_m": (0.007, 0.008),
            "plate_thickness_m": (0.0037, 0.0043),
            "head_thickness_m": (0.0027, 0.0033),
        },
        operating_params={
            "preload_n": (850.0, 1150.0),
            "friction": (0.15, 0.25),
            "lateral_m": (5e-6, 9e-6),
        },
        reference={
            "name": "Native volumetric pretension and surface-to-surface CalculiX contact",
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
