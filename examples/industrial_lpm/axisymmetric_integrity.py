"""Moving axisymmetric integrity campaign with actual FV/FEM provenance."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.axisymmetric_integrity import (
    LIMITATIONS,
    AxisymmetricIntegrityConfig,
    AxisymmetricIntegrityResult,
    audit_axisymmetric,
    mechanical_mesh,
    profiles,
    solve_axisymmetric_integrity,
    thermoelastic,
)

CASE_NAME = "axisymmetric_pipe_integrity"
FIELDS = {
    "wall_temperature_k": "K",
    "radial_stress_pa": "Pa",
    "axial_stress_pa": "Pa",
    "hoop_stress_pa": "Pa",
    "von_mises_pa": "Pa",
    "remaining_thickness_m": "m",
    "damage_index": "1",
}


def config_for(g, o):
    return AxisymmetricIntegrityConfig(**g, **o)


def envelope(nodes, c, folder):
    """Revolve the actual reconstructed meridional contour for display."""
    grid = nodes.reshape(c.axial_cells + 1, c.radial_cells + 1, 2)
    theta = np.arange(24) * 2 * np.pi / 24
    contours = np.stack((grid[:, 0], grid[:, -1]), axis=1)
    rings = np.stack(
        (
            contours[:, :, 0, None] * np.cos(theta),
            contours[:, :, 0, None] * np.sin(theta),
            np.broadcast_to(contours[:, :, 1, None], (c.axial_cells + 1, 2, 24)),
        ),
        axis=-1,
    )
    verts = rings.reshape(-1, 3)
    idx = np.arange(len(verts)).reshape(c.axial_cells + 1, 2, 24)
    tri = []
    for i in range(c.axial_cells):
        for side in range(2):
            for j in range(24):
                k = (j + 1) % 24
                a, b, d, e = (
                    idx[i, side, j],
                    idx[i, side, k],
                    idx[i + 1, side, j],
                    idx[i + 1, side, k],
                )
                pair = ((a, b, e), (a, e, d))
                tri.extend(pair if side else [tuple(reversed(f)) for f in pair])
    for i in (0, c.axial_cells):
        for j in range(24):
            k = (j + 1) % 24
            a, b, d, e = idx[i, 0, j], idx[i, 0, k], idx[i, 1, j], idx[i, 1, k]
            pair = ((a, b, e), (a, e, d))
            tri.extend(pair if i == 0 else [tuple(reversed(f)) for f in pair])
    tri = np.asarray(tri, int)
    v = verts[tri]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    points = v.mean(axis=1)
    np.savez_compressed(
        folder / "geometry.npz",
        vertices_m=verts,
        surface_triangles=tri,
        surface_points_m=points,
        surface_normals=normal,
        meridional_nodes_rz_m=nodes,
    )
    with (folder / "surface.obj").open("w") as f:
        f.write("# Axisymmetric revolved envelope; not a 3D FE solution\n")
        for x in verts:
            f.write("v " + " ".join(map(str, x)) + "\n")
        for x in tri:
            f.write("f " + " ".join(map(str, x + 1)) + "\n")
    return points, normal


def labels(r):
    c = r.config
    # Query at initial Q4 centers only (no outcome-dependent geometry); thickness is actual final FV column
    # thickness. Native thermal fields are mapped by matching logical cells.
    q = r.nodes_rz_m[0][r.elements].mean(axis=1)
    query = np.column_stack((q[:, 0], np.zeros(len(q)), q[:, 1]))
    sigma = r.stress_pa[-1].reshape(-1, 4)
    target = np.column_stack(
        (
            r.wall_temperature_k[-1].ravel(),
            sigma[:, 0],
            sigma[:, 1],
            sigma[:, 2],
            r.von_mises_pa[-1].ravel(),
            np.repeat(r.outer_radius_m - r.inner_radius_m[-1], c.radial_cells),
            np.repeat(r.damage_index[-1], c.radial_cells),
        )
    )
    return query, target


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_axisymmetric_integrity(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    points, normals = envelope(r.nodes_rz_m[0], c, folder)
    final = folder / "final_envelope"
    final.mkdir()
    envelope(r.nodes_rz_m[-1], c, final)
    q, t = labels(r)
    np.savez_compressed(
        folder / "native_fields.npz",
        **{f.name: getattr(r, f.name) for f in fields(r) if f.name != "config"},
        lpm_query_m=q,
        lpm_target=t,
    )
    meta = {
        "solver": "PINNeAPPle moving annular 2D thermal FV + axisymmetric Q4 thermoelastic FEM",
        "solver_module": "pinneapple_simulation.oilfield.axisymmetric_integrity",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "limitations": LIMITATIONS,
        "query_semantics": "Initial Q4 centroid coordinates at theta=0; final logical-cell mapped FV temperatures, element-center stress; cycle index is illustrative axial inner element range, not measured life. Initial and final envelopes are revolved display geometry.",
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return points, normals, q, t


def audit_native(path, g, o, query, target):
    """Independent hydraulic, corrosion, thermal storage and selected FE replay."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    required = {f.name for f in fields(AxisymmetricIntegrityResult) if f.name != "config"}
    if not required.issubset(a) or any(not np.isfinite(a[k]).all() for k in required):
        raise ValueError("missing/nonfinite axisymmetric evidence")
    r = AxisymmetricIntegrityResult(c, **{k: a[k] for k in required})
    n = c.cycles * int(np.ceil(c.cycle_s / c.step_s))
    dt = c.duration_s / n
    nx, nr = c.axial_cells, c.radial_cells
    if (
        r.wall_temperature_k.shape != (n + 1, nx, nr)
        or r.stress_pa.shape != (n + 1, nx, nr, 4)
        or r.inner_radius_m.shape != (n + 1, nx)
        or r.step_mass_flux_kg_s.shape != (n, nx + 1)
        or not np.allclose(r.time_s, np.arange(n + 1) * dt, rtol=0, atol=1e-8)
    ):
        raise ValueError("native shape/time mismatch")
    initial, ro, ambient = profiles(c)
    if not (
        np.allclose(initial, r.inner_radius_m[0])
        and np.allclose(ro, r.outer_radius_m)
        and np.allclose(ambient, r.ambient_k)
    ):
        raise ValueError("geometry profile mismatch")
    # Verify actual pressure, thermal schedule and laminar conductance.
    ph = 2 * np.pi * r.time_s[1:] / c.cycle_s
    pout = c.pressure_reference_pa + c.pressure_amplitude_pa * np.sin(ph)
    pin = pout + c.pressure_head_pa
    tin = c.inlet_mean_k + c.inlet_amplitude_k * np.sin(ph)
    if not np.allclose(
        r.step_boundary_values,
        np.column_stack((pin, pout, tin, np.full(n, c.outlet_reservoir_k))),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("boundary schedule mismatch")
    resistance = 8 * c.fluid_viscosity_pa_s * (c.dx_m / 2) / (np.pi * r.inner_radius_m[1:] ** 4)
    conductance = np.column_stack(
        (resistance[:, 0], resistance[:, :-1] + resistance[:, 1:], resistance[:, -1])
    )
    flux = (
        -c.fluid_density_kg_m3
        * np.diff(np.column_stack((pin, r.pressure_pa[1:], pout)), axis=1)
        / conductance
    )
    if not np.allclose(flux, r.step_mass_flux_kg_s, rtol=1e-8, atol=1e-8):
        raise ValueError("hydraulic flux mismatch")
    x = (np.arange(nx) + 0.5) / nx
    rate = (
        c.corrosion_rate_ref_m_s
        * c.corrosion_activity
        * (1 + 0.2 * np.sin(2 * np.pi * x))
        * np.exp(
            c.activation_j_mol
            / 8.31446261815324
            * (1 / c.corrosion_reference_k - 1 / r.wall_temperature_k[:-1, :, 0])
        )
    )
    if not np.allclose(np.diff(r.inner_radius_m, axis=0), dt * rate, rtol=1e-8, atol=1e-12):
        raise ValueError("corrosion recurrence mismatch")
    removed = (
        np.pi
        * c.dx_m
        * np.diff(r.inner_radius_m**2, axis=0)
        * c.wall_capacity_j_m3_k
        * r.wall_temperature_k[:-1, :, 0]
    )
    if not np.allclose(removed, r.step_wall_removed_energy_j, rtol=1e-9, atol=1e-7):
        raise ValueError("removed energy mismatch")
    # Reconstruct independent ambient and axial overlap face heat fluxes.
    edges = r.inner_radius_m[1:, :, None] + (ro[None, :] - r.inner_radius_m[1:])[
        :, :, None
    ] * np.linspace(0, 1, nr + 1)
    mid = 0.5 * (edges[:, :, :-1] + edges[:, :, 1:])
    rout = np.log(edges[:, :, -1] / mid[:, :, -1]) / (2 * np.pi * c.dx_m * c.wall_k_w_m_k) + 1 / (
        2 * np.pi * c.dx_m * edges[:, :, -1] * c.outer_film_w_m2_k
    )
    expected_outer = (r.wall_temperature_k[1:, :, -1] - ambient[None, :]) / rout
    low = np.maximum(edges[:, :-1, :-1, None], edges[:, 1:, None, :-1])
    high = np.minimum(edges[:, :-1, 1:, None], edges[:, 1:, None, 1:])
    shared = np.pi * np.maximum(0.0, high**2 - low**2)
    expected_axial = np.sum(
        shared
        * c.wall_k_w_m_k
        / c.dx_m
        * (r.wall_temperature_k[1:, :-1, :, None] - r.wall_temperature_k[1:, 1:, None, :]),
        axis=(2, 3),
    )
    if (
        not np.allclose(expected_outer, r.step_outer_heat_w, rtol=1e-9, atol=1e-8)
        or not np.allclose(expected_axial, r.step_axial_heat_w[:, 1:-1], rtol=1e-9, atol=1e-8)
        or np.any(r.step_axial_heat_w[:, [0, -1]] != 0)
    ):
        raise ValueError("independent axial/ambient heat flux mismatch")
    hoop = r.stress_pa[:, :, 0, 2]
    count = n // c.cycles
    span = np.stack(
        [np.ptp(hoop[k * count : (k + 1) * count + 1], axis=0) for k in range(c.cycles)]
    )
    damage = np.sum(
        (span / c.sn_reference_range_pa) ** c.sn_exponent / c.sn_reference_cycles, axis=0
    )
    if (
        not np.allclose(span, r.cycle_stress_range_pa, rtol=1e-10, atol=1e-6)
        or not np.allclose(damage, r.damage_index[-1], rtol=1e-10, atol=1e-12)
        or np.any(np.diff(r.damage_index, axis=0) < 0)
    ):
        raise ValueError("cycle index mismatch")
    threshold = ro - c.remaining_threshold_fraction * (ro - initial)
    observed = r.inner_radius_m[-1] >= threshold
    event = np.full(nx, c.duration_s, dtype=float)
    for k in np.flatnonzero(observed):
        j = np.flatnonzero(r.inner_radius_m[:, k] >= threshold[k])[0]
        event[k] = r.time_s[j - 1] + (threshold[k] - r.inner_radius_m[j - 1, k]) / rate[j - 1, k]
    if not np.array_equal(observed, r.threshold_observed) or not np.allclose(
        event, r.threshold_observation_time_s, rtol=1e-10, atol=1e-8
    ):
        raise ValueError("threshold/censoring mismatch")
    # Rebuild actual geometry and full FE solution at initial, intermediate
    # and final times; every archived step additionally has constitutive
    # and energy recurrence checked by audit_axisymmetric.
    for j in sorted({0, n // 2, n}):
        nodes, els = mechanical_mesh(c, r.inner_radius_m[j], ro)[:2]
        if not np.allclose(nodes, r.nodes_rz_m[j], rtol=1e-12, atol=1e-12) or not np.array_equal(
            els, r.elements
        ):
            raise ValueError("FE mesh mismatch")
        _, _, u, eps, sigma, vm, ledger = thermoelastic(
            c, r.inner_radius_m[j], ro, r.pressure_pa[j], r.wall_temperature_k[j]
        )
        for v, w in (
            (u, r.displacement_rz_m[j]),
            (eps, r.strain[j]),
            (sigma, r.stress_pa[j]),
            (vm, r.von_mises_pa[j]),
        ):
            if not np.allclose(v, w, rtol=1e-8, atol=1e-5):
                raise ValueError("FE replay mismatch")
    q, t = labels(r)
    if not all(
        np.allclose(v, w, rtol=1e-6, atol=1e-6)
        for v, w in ((q, query), (t, target), (q, a["lpm_query_m"]), (t, a["lpm_target"]))
    ):
        raise ValueError("target alignment mismatch")
    result = max(audit_axisymmetric(r).values())
    if result > 1e-7:
        raise ValueError("axisymmetric conservation mismatch")
    return result


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Axisymmetric moving-wall thermoelastic spool",
        domain="civil integrity research",
        fields=FIELDS,
        field_scale=(350.0, 2e7, 5e7, 5e7, 5e7, 0.012, 0.001),
        characteristic_length_m=1.0,
        geometry_params={
            "length_m": (0.7, 0.9),
            "inner_radius_m": (0.032, 0.038),
            "wall_thickness_m": (0.010, 0.014),
            "taper_fraction": (0.07, 0.16),
        },
        operating_params={
            "external_pressure_pa": (1.8e6, 2.2e6),
            "pressure_amplitude_pa": (3e5, 5e5),
            "inlet_mean_k": (395.0, 420.0),
            "inlet_amplitude_k": (10.0, 25.0),
            "ambient_k": (292.0, 308.0),
            "ambient_variation_k": (7.0, 15.0),
            "corrosion_activity": (0.8, 1.2),
            "inner_film_w_m2_k": (150.0, 210.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle moving annular 2D FV and axisymmetric Q4 FEM",
            "implements": "solver",
            "provenance": "Independent fluid/heat/degradation ledgers and actual linear thermoelastic FE force/equilibrium and selected replay.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        pts, normal, q, t = native_fields(
            spec.geometry, spec.operating, Path(native_dir) / spec.label
        )
        return pp.lpm.case(spec, points=pts, normals=normal, query=q, target=t)

    return p, simulate
