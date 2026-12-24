"""Cylindrical DRI / BF shaft solid-phase reduction slice, axial FV LPM."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.reduction_shaft import (
    INVARIANTS,
    LIMITATIONS,
    STATE,
    ShaftConfig,
    solve_reduction_shaft,
)

CASE_NAME = "iron_reduction_shaft"
FIELDS = {
    "gas_temperature_k": "K",
    "solid_temperature_k": "K",
    "h2_mole_fraction": "1",
    "h2o_mole_fraction": "1",
    "co_mole_fraction": "1",
    "co2_mole_fraction": "1",
    "n2_mole_fraction": "1",
    "oxygen_removal_fraction": "1",
}


def cylinder_surface(radius, length, folder, sectors=32):
    """Sample cylindrical envelope; not a three-dimensional solver mesh."""
    theta = np.arange(sectors) * 2 * np.pi / sectors
    ring = radius * np.column_stack((np.cos(theta), np.sin(theta)))
    vertices = np.vstack(
        [
            np.column_stack((ring, np.zeros(sectors))),
            np.column_stack((ring, np.full(sectors, length))),
            [[0, 0, 0], [0, 0, length]],
        ]
    )
    i = np.arange(sectors)
    j = (i + 1) % sectors
    faces = np.vstack(
        [
            np.column_stack([i, j, j + sectors]),
            np.column_stack([i, j + sectors, i + sectors]),
            np.column_stack([i, np.full(sectors, 2 * sectors), j]),
            np.column_stack([i + sectors, j + sectors, np.full(sectors, 2 * sectors + 1)]),
        ]
    )
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    points = tri.mean(axis=1)
    np.savez_compressed(
        folder / "geometry.npz",
        vertices_m=vertices,
        surface_triangles=faces,
        surface_points_m=points,
        surface_normals=normals,
    )
    with (folder / "surface.obj").open("w", encoding="utf-8") as f:
        f.write("# Cylindrical envelope illustration; axial FV solver, no 3-D mesh\n")
        for xyz in vertices:
            f.write("v " + " ".join(map(str, xyz)) + "\n")
        for face in faces:
            f.write("f " + " ".join(map(str, face + 1)) + "\n")
    return points, normals


def simulate_native(g, o, folder):
    folder = Path(folder)
    c = ShaftConfig(**g, **o, cells=48)
    r = solve_reduction_shaft(c)
    folder.mkdir(parents=True, exist_ok=False)
    points, normals = cylinder_surface(c.radius_m, c.length_m, folder)
    query = np.column_stack((np.zeros(c.cells), np.zeros(c.cells), r.z_m))
    # Every query is the centreline coordinate of an actual axial cell.
    # Targets are cross-section AVERAGES, not 3-D pointwise measurements.
    target = np.column_stack(
        (
            r.gas_temperature_k[-1],
            r.solid_temperature_k[-1],
            r.gas_mole_fraction[-1],
            r.oxygen_removal_fraction[-1],
        )
    )
    if (
        np.any(target[:, 2:] < -1e-10)
        or np.any(target[:, 2:] > 1.0 + 1e-10)
        or not np.allclose(target[:, 2:7].sum(axis=1), 1.0, atol=1e-10, rtol=0)
    ):
        raise RuntimeError("native gas/solid species domain failed")
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=r.time_s,
        z_edges_m=r.z_edges_m,
        state=r.state,
        state_names=np.array(STATE),
        cumulative_inlet=r.cumulative_inlet,
        cumulative_outlet=r.cumulative_outlet,
        cumulative_reaction_mol=r.cumulative_reaction_mol,
        inventory=r.inventory,
        residual=r.residual,
        relative_residual=r.relative_residual,
        invariant_names=np.array(INVARIANTS),
        lpm_query_m=query,
        lpm_target=target,
        lpm_field_names=np.array(tuple(FIELDS)),
        cross_section_area_m2=c.area_m2,
    )
    provenance = {
        "solver": "PINNeAPPle conservative 1-D transient finite-volume reduction shaft",
        "solver_module": "pinneapple_simulation.metallurgy.reduction_shaft",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry_parameters": g,
        "operating_parameters": o,
        "geometry": "Cylinder envelope only; actual solver uses axial slabs of constant area",
        "query_semantics": "Axial cell-centre coordinates representing cross-sectional averages, not pointwise 3-D fields",
        "units": {
            "state[:7]": "mol species or bound atoms per bulk bed m³",
            "state[7:]": "J per bulk bed m³",
            "cumulative_inlet/outlet[:7]": "mol",
            "cumulative_inlet/outlet[7:]": "J",
        },
        "diagnostics": r.diagnostics(),
        "limit": LIMITATIONS,
        "physics_validation": "Conservation/bounds checks only, no experiment or process validation",
    }
    (folder / "provenance.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n"
    )
    return points, normals, query, target


def audit_native_ledger(path, geometry, operating, query, target):
    """Recalculate native elemental/energy closure from raw archived state/flux.

    Independent expression of the six invariants (not use of the solver's
    precomputed residual). This checks the reference, never surrogate PDEs.
    """
    c = ShaftConfig(**geometry, **operating, cells=48)
    with np.load(path, allow_pickle=False) as d:
        state = d["state"]
        inputs, outputs = d["cumulative_inlet"], d["cumulative_outlet"]
        z = d["z_edges_m"]
        time = d["time_s"]
        raw_query, raw_target = d["lpm_query_m"], d["lpm_target"]
    if (
        state.shape != (c.snapshots, c.cells, len(STATE))
        or inputs.shape != (c.snapshots, len(STATE))
        or outputs.shape != inputs.shape
        or z.shape != (c.cells + 1,)
        or time.shape != (c.snapshots,)
        or not np.allclose(z, np.linspace(0.0, c.length_m, c.cells + 1))
        or not np.allclose(time, np.linspace(0.0, c.duration_s, c.snapshots))
        or not all(np.isfinite(a).all() for a in (state, inputs, outputs, raw_query, raw_target))
        or not np.allclose(raw_query, query, rtol=1e-6, atol=1e-8)
        or not np.allclose(raw_target, target, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("incomplete or misaligned native shaft archive")

    def elements(a):
        h2, h2o, co, co2, n2, fe, o, eg, es = np.moveaxis(a, -1, 0)
        return np.stack(
            (
                fe,
                h2o + co + 2 * co2 + o,
                2 * (h2 + h2o),
                co + co2,
                2 * n2,
                eg + es + c.enthalpy_h2_j_mol_o * h2o + c.enthalpy_co_j_mol_o * co2,
            ),
            axis=-1,
        )

    invent = elements(state.sum(axis=1) * (np.pi * c.radius_m**2 * c.length_m / c.cells))
    inflow, outflow = elements(inputs), elements(outputs)
    delta = invent - invent[0] - inflow + outflow
    scale = np.maximum(1.0, np.abs(invent[0]) + np.abs(inflow) + np.abs(outflow))
    return float(np.max(np.abs(delta / scale)))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil iron reduction shaft: cross-section-averaged transient fields",
        domain="metallurgical engineering, DRI and solid-phase BF shaft slice",
        fields=FIELDS,
        field_scale=(1000.0, 1000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.02),
        characteristic_length_m=8.0,
        geometry_params={"radius_m": (1.0, 1.5), "length_m": (5.0, 8.0)},
        operating_params={
            "gas_bulk_flow_m3_s": (2.0, 4.0),
            "solid_speed_m_s": (0.0006, 0.0014),
            "gas_inlet_k": (1090.0, 1250.0),
            "solid_inlet_k": (740.0, 820.0),
            "feed_h2": (0.35, 0.60),
            "feed_co": (0.15, 0.25),
            "duration_s": (600.0, 1000.0),
        },
        tolerance=0.12,
        reference={
            "name": "PINNeAPPle 1-D conservative transient FV",
            "implements": "solver",
            "provenance": "Native axial slab state, cumulative flux and reaction ledger; not a 3-D field",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        points, normals, query, target = simulate_native(
            spec.geometry, spec.operating, Path(native_dir) / spec.label
        )
        return pp.lpm.case(spec, points=points, normals=normals, query=query, target=target)

    return p, simulate
