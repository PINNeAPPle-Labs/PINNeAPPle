"""Civil aerospace ground storage: stationary, inert protective thermal sleeve.

A generic cylindrical insulated storage jacket for temperature-sensitive
civil scientific cargo on the ground. This is not a flight article,
propulsion model, aerodynamics, launch vehicle sizing, or flight simulation.
Native steady solid conduction; a closed-form annular solution independently
screens the numerical labels. No certification or operational claims.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .industrial_geometry import revolve_profile, validate_hex

CASE_NAME = "civil_aerospace_ground_storage"
SCOPE = (
    "Stationary civilian aerospace ground storage jacket; homogeneous annular solid, "
    "fixed inner/outer temperatures and insulated ends. No flight article, propulsion, "
    "aerodynamics, trajectory, radiation, joints, or actual vehicle qualification."
)


def geometry(g, *, sectors=48, radial=5, axial=8):
    r, t, h = (float(g[k]) for k in ("inner_radius_m", "insulation_m", "height_m"))
    if not all(np.isfinite([r, t, h])) or min(r, t, h) <= 0:
        raise ValueError("positive finite storage jacket dimensions required")
    z = np.linspace(0, h, axial + 1)
    return revolve_profile(
        z, np.full_like(z, r), np.full_like(z, r + t), sectors=sectors, radial=radial
    )


def analytic(g, o, xyz):
    """Independent steady homogeneous annulus temperature (insulated ends)."""
    r = g["inner_radius_m"]
    ro = r + g["insulation_m"]
    radius = np.linalg.norm(np.asarray(xyz)[:, :2], axis=1)
    return o["inside_k"] + (o["outside_k"] - o["inside_k"]) * np.log(radius / r) / np.log(ro / r)


def deck(g, o):
    mesh, tags = geometry(g)
    ti, to = o["inside_k"], o["outside_k"]
    if not np.isfinite([ti, to]).all() or not 0 < ti < to:
        raise ValueError("ordered positive temperatures required")
    # Constant conductivity is fixed, since varying it would not change the
    # steady prescribed-temperature field or make a distinct thermal input.
    lines = ["*HEADING", SCOPE, "*NODE, NSET=NALL"]
    lines.extend(
        f"{i + 1}, " + ", ".join(format(0.0 if abs(v) < 1e-14 else v, ".12g") for v in p)
        for i, p in enumerate(mesh.nodes)
    )
    lines.append("*ELEMENT, TYPE=DC3D8, ELSET=JACKET")
    lines.extend(f"{i + 1}, " + ", ".join(str(j + 1) for j in c) for i, c in enumerate(mesh.cells))
    lines += [
        "*MATERIAL, NAME=INSULATION",
        "*CONDUCTIVITY",
        "0.08",
        "*SOLID SECTION, ELSET=JACKET, MATERIAL=INSULATION",
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
        f"NALL, {ti:.12g}",
        "*STEP",
        "*HEAT TRANSFER, STEADY STATE",
        "1., 1.",
        "*BOUNDARY",
    ]
    for tag, temp in (("inside", ti), ("outside", to)):
        for n in np.unique(mesh.surface_faces[tags == tag]):
            lines.append(f"{n + 1}, 11, 11, {temp:.12g}")
    lines += ["*NODE FILE", "NT", "*EL FILE", "HFL", "*END STEP"]
    return "\n".join(lines) + "\n", mesh, tags


def simulate_native(g, o, folder):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    text, mesh, tags = deck(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    result = run_native_case(
        NativeCase(text, "SI", required_fields=("NDTEMP", "FLUX")), folder / "ccx", timeout=120.0
    )
    ids = np.arange(1, len(mesh.nodes) + 1)
    actual = result.frd.node_ids
    if set(actual) != set(ids):
        raise ValueError("ground jacket native node identity mismatch")
    byid = {int(v): i for i, v in enumerate(actual)}
    xyz = result.frd.coordinates[[byid[int(i)] for i in ids]]
    if not np.allclose(xyz, mesh.nodes, rtol=8e-6, atol=1e-7):
        raise ValueError("ground jacket coordinate mismatch")
    if {tuple(sorted(e.node_ids)) for e in result.frd.elements} != {
        tuple(sorted(c + 1)) for c in mesh.cells
    }:
        raise ValueError("ground jacket native connectivity mismatch")
    matched = validate_hex(xyz, mesh.cells)
    target = result.field("NDTEMP").aligned(ids)[:, :1]
    flux = result.field("FLUX").aligned(ids)
    exact = analytic(g, o, xyz)
    delta = o["outside_k"] - o["inside_k"]
    error = float(np.max(np.abs(target[:, 0] - exact)) / delta)
    if (
        not np.isfinite(target).all()
        or not np.isfinite(flux).all()
        or error > 0.02
        or target.min() < o["inside_k"] - 0.1
        or target.max() > o["outside_k"] + 0.1
    ):
        raise RuntimeError("native ground jacket conduction failed analytic/envelope admission")
    matched.export(folder)
    np.savez_compressed(
        folder / "native_fields.npz",
        query_m=xyz,
        target=target,
        heat_flux_w_m2=flux,
        exact_annular_temperature_k=exact,
        surface_group=tags,
    )
    info = {
        "solver": "CalculiX steady thermal conduction",
        "version": result.manifest["solver_version"],
        "scope": SCOPE,
        "native_manifest": result.manifest,
        "geometry_parameters": g,
        "operating_parameters": o,
        "n_cells": len(mesh.cells),
        "n_nodes": len(ids),
        "max_error_fraction_of_applied_temperature_difference": error,
        "temperature_min_k": float(target.min()),
        "temperature_max_k": float(target.max()),
        "production_approved": False,
    }
    (folder / "provenance.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return matched, xyz, target


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    problem = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Stationary civilian aerospace ground cargo thermal storage",
        domain="civil aerospace ground infrastructure",
        fields={"temperature_k": "K"},
        field_scale=(300.0,),
        characteristic_length_m=4.0,
        geometry_params={
            "height_m": (3.0, 5.0),
            "inner_radius_m": (0.8, 1.2),
            "insulation_m": (0.12, 0.25),
        },
        operating_params={"inside_k": (290.0, 298.0), "outside_k": (310.0, 325.0)},
        tolerance=0.015,
        reference={
            "name": "CalculiX native steady annular conduction",
            "implements": "solver",
            "provenance": "Native coordinates and element IDs match, temperature screened against exact annular conduction",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe label")
        mesh, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=mesh.points, normals=mesh.normals, query=q, target=t)

    return problem, simulate
