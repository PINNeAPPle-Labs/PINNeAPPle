"""Axisymmetric DRI / BF solid-phase reduction slice, annular FV LPM."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.axisymmetric_shaft import (
    AxisymmetricShaftConfig,
    solve_axisymmetric_shaft,
)
from pinneapple_simulation.metallurgy.reduction_shaft import INVARIANTS, STATE

from .reduction_shaft import cylinder_surface

CASE_NAME = "iron_reduction_axisymmetric"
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


def simulate_native(g, o, folder):
    folder = Path(folder)
    c = AxisymmetricShaftConfig(**g, **o, cells=48, radial_cells=8)
    r = solve_axisymmetric_shaft(c)
    folder.mkdir(parents=True, exist_ok=False)
    points, normals = cylinder_surface(c.radius_m, c.length_m, folder)
    # Actual 2-D annular mesh connectivity; no claim of azimuthally resolved physics.
    zedge, redge = np.meshgrid(r.z_edges_m, r.r_edges_m, indexing="ij")
    nodes = np.column_stack((redge.ravel(), np.zeros(redge.size), zedge.ravel()))
    ids = np.arange(redge.size).reshape(redge.shape)
    quads = np.column_stack(
        (ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel())
    )
    np.savez_compressed(
        folder / "annular_mesh.npz",
        nodes_m=nodes,
        quads=quads,
        volume_m3=np.tile(np.pi * np.diff(r.r_edges_m**2) * c.length_m / c.cells, c.cells),
    )
    surface = folder / "surface.obj"
    surface.write_text(
        surface.read_text().replace(
            "axial FV solver, no 3-D mesh", "annular r-z FV solver, no 3-D mesh"
        )
    )
    zz, rr = np.meshgrid(r.z_m, r.r_m, indexing="ij")
    query = np.column_stack((rr.ravel(), np.zeros(rr.size), zz.ravel()))
    target = np.column_stack(
        (
            r.gas_temperature_k[-1].ravel(),
            r.solid_temperature_k[-1].ravel(),
            r.gas_mole_fraction[-1].reshape(-1, 5),
            r.oxygen_removal_fraction[-1].ravel(),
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
        r_edges_m=r.r_edges_m,
        cumulative_wall_heat_j=r.cumulative_wall_heat_j,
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
        "solver": "PINNeAPPle conservative axisymmetric r-z transient finite-volume reduction shaft",
        "solver_module": "pinneapple_simulation.metallurgy.axisymmetric_shaft",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry_parameters": g,
        "operating_parameters": o,
        "geometry": "Cylinder envelope for display; native annular r-z FV cells archived separately",
        "query_semantics": "Meridional annular cell-average values at volume centroid coordinates; invariant to azimuth",
        "units": {
            "state[:7]": "mol species or bound atoms per bulk bed m³",
            "state[7:]": "J per bulk bed m³",
            "cumulative_inlet/outlet[:7]": "mol",
            "cumulative_inlet/outlet[7:]": "J",
        },
        "diagnostics": r.diagnostics(),
        "limit": r.diagnostics()["limitations"],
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
    c = AxisymmetricShaftConfig(**geometry, **operating, cells=48, radial_cells=8)
    with np.load(path, allow_pickle=False) as d:
        state = d["state"]
        inputs, outputs = d["cumulative_inlet"], d["cumulative_outlet"]
        z = d["z_edges_m"]
        time = d["time_s"]
        radial, wall = d["r_edges_m"], d["cumulative_wall_heat_j"]
        raw_query, raw_target = d["lpm_query_m"], d["lpm_target"]
    if (
        state.shape != (c.snapshots, c.cells, c.radial_cells, len(STATE))
        or inputs.shape != (c.snapshots, len(STATE))
        or outputs.shape != inputs.shape
        or z.shape != (c.cells + 1,)
        or radial.shape != (c.radial_cells + 1,)
        or not np.allclose(radial, np.linspace(0, c.radius_m, c.radial_cells + 1))
        or wall.shape != time.shape
        or time.shape != (c.snapshots,)
        or not np.allclose(z, np.linspace(0.0, c.length_m, c.cells + 1))
        or not np.allclose(time, np.linspace(0.0, c.duration_s, c.snapshots))
        or not all(
            np.isfinite(a).all() for a in (state, inputs, outputs, raw_query, raw_target, wall)
        )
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

    if wall[0] != 0 or np.any(state[..., :7] < -1e-10):
        raise ValueError("invalid initial wall ledger or species")
    last = state[-1]
    gas = last[..., :5] / last[..., :5].sum(axis=-1, keepdims=True)
    from_raw = np.column_stack(
        (
            last[..., 7].ravel() / c.gas_capacity,
            last[..., 8].ravel() / c.solid_capacity_j_m3_k,
            gas.reshape(-1, 5),
            (1 - last[..., 6] / (last[..., 5] * c.inlet_oxygen_per_fe)).ravel(),
        )
    )
    centers = 2 / 3 * (radial[1:] ** 3 - radial[:-1] ** 3) / np.diff(radial**2)
    zz, rr = np.meshgrid((z[:-1] + z[1:]) / 2, centers, indexing="ij")
    from_mesh = np.column_stack((rr.ravel(), np.zeros(rr.size), zz.ravel()))
    if not np.allclose(from_raw, raw_target, rtol=1e-6, atol=1e-8) or not np.allclose(
        from_mesh, raw_query
    ):
        raise ValueError("native target or coordinates do not match raw fields")
    volume = np.pi * np.diff(radial**2) * c.length_m / c.cells
    invent = elements((state * volume[None, None, :, None]).sum(axis=(1, 2)))
    inflow, outflow = elements(inputs), elements(outputs)
    delta = invent - invent[0] - inflow + outflow
    delta[:, -1] += wall
    scale = np.maximum(1.0, np.abs(invent[0]) + np.abs(inflow) + np.abs(outflow))
    scale[:, -1] += np.abs(wall)
    return float(np.max(np.abs(delta / scale)))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil iron reduction shaft: axisymmetric transient fields",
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
            "wall_h_w_m2_k": (5.0, 30.0),
        },
        tolerance=0.12,
        reference={
            "name": "PINNeAPPle axisymmetric conservative transient FV",
            "implements": "solver",
            "provenance": "Native annular r-z state, cumulative boundary flux, wall heat and reaction ledger; axisymmetric only",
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
