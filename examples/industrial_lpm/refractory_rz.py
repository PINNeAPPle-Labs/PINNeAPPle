"""Nonmatching annular r-z refractory case with full independent replay."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.refractory_rz import (
    RefractoryRZConfig,
    axial_edges,
    moving_edges,
    solve_refractory_rz,
)

from .refractory_life import geometry

CASE_NAME = "refractory_recession_rz"
FIELDS = {"temperature_k": "K", "recession_m": "m"}


def config_for(g, o):
    return RefractoryRZConfig(**g, **o)


def reference_queries(c, edges):
    mid = (edges[:, 1:] + edges[:, :-1]) / 2
    z = (np.arange(c.axial_cells) + 0.5) * c.height_m / c.axial_cells
    return np.column_stack(
        (mid.ravel(), np.zeros(mid.size), np.broadcast_to(z[:, None], mid.shape).ravel())
    )


def stepped_surface(c, inner, path, sectors=48):
    """Exact staircase meridional boundary swept into faceted azimuthal surface.

    This display mesh has no azimuthally resolved physics. Inner axial segments
    and ledges, outer wall, and both ends are explicit.
    """
    z = axial_edges(c)
    theta = 2 * np.pi * np.arange(sectors) / sectors
    verts = []
    faces = []

    def ring(radius, level):
        i = len(verts)
        verts.extend(
            np.column_stack(
                (radius * np.cos(theta), radius * np.sin(theta), np.full(sectors, level))
            ).tolist()
        )
        return np.arange(i, i + sectors)

    def join(a, b):
        for i in range(sectors):
            j = (i + 1) % sectors
            faces.append([int(a[i]), int(a[j]), int(b[j]), int(b[i])])

    # Explicit exact piecewise radius; coincident rings allowed as display
    # surface, not a conforming solver or CAD solid.
    previous = None
    for i, r in enumerate(inner):
        bottom, top = ring(r, z[i]), ring(r, z[i + 1])
        join(bottom, top)
        if previous is not None and not np.isclose(inner[i - 1], r, rtol=0, atol=1e-12):
            join(previous, bottom)
        previous = top
    join(ring(c.outer_radius_m, 0.0), ring(c.outer_radius_m, c.height_m))
    join(ring(inner[0], 0.0), ring(c.outer_radius_m, 0.0))
    join(ring(inner[-1], c.height_m), ring(c.outer_radius_m, c.height_m))
    with Path(path).open("w") as f:
        f.write("# faceted actual r-z staircase boundary, not 3D simulation\n")
        for v in verts:
            f.write("v " + " ".join(map(str, v)) + "\n")
        for face in faces:
            f.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def archive_fields(r, path):
    c = r.config
    initial = moving_edges(c, r.inner_radius_m[0])
    final = moving_edges(c, r.inner_radius_m[-1])
    query = reference_queries(c, initial)
    target = np.column_stack(
        (
            r.temperature_k[-1].ravel(),
            np.broadcast_to(r.recession_m[-1, :, None], r.temperature_k[-1].shape).ravel(),
        )
    )
    arrays = {k: v for k, v in vars(r).items() if k != "config"}
    np.savez_compressed(
        path,
        **arrays,
        z_edges_m=axial_edges(c),
        initial_edges_m=initial,
        final_edges_m=final,
        native_final_query_m=reference_queries(c, final),
        lpm_query_m=query,
        lpm_target=target,
    )
    return query, target


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_refractory_rz(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = geometry(c, c.initial_inner_radius_m)
    mesh.export(folder)
    stepped_surface(c, r.inner_radius_m[-1], folder / "final_stepped_surface.obj")
    q, target = archive_fields(r, folder / "native_fields.npz")
    # Actual nonmatching r-z volume-cell corners, not conforming hex geometry.
    z = axial_edges(c)
    edges = moving_edges(c, r.inner_radius_m[-1])
    np.savez_compressed(
        folder / "final_annular_mesh.npz",
        z_edges_m=z,
        r_edges_m=edges,
        cell_volume_m3=np.pi * np.diff(z)[:, None] * np.diff(edges**2, axis=1),
    )
    meta = {
        "solver": "PINNeAPPle conservative nonmatching moving annular r-z FV",
        "solver_module": "pinneapple_simulation.metallurgy.refractory_rz",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "limitations": r.diagnostics()["limitations"],
        "query_semantics": "Initial reference cell index/coordinates, no final geometry leakage; local axial recession repeated only over each column's radial cells.",
        "geometry_semantics": "Actual independent annular slices and stepped final surface OBJ; surface faceting for display only.",
        "threshold_semantics": "Right-censored per axial cell, not actual service life.",
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, target


def audit_config(path, c, query, target):
    """Independent recurrence: replay every archived step with actual shared
    axial overlap conductance, radial power, wear/remap, local energy and events.
    No use of the solver's geometry, flux or remap helpers.
    """
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("nonfinite native refractory r-z archive")
    t = a["time_s"]
    rad = a["inner_radius_m"]
    T = a["temperature_k"]
    nz, nw, nb = c.axial_cells, c.working_cells, c.backing_cells
    nr = nw + nb
    n = len(t) - 1
    dz = c.height_m / nz
    if (
        t.ndim != 1
        or n < 1
        or rad.shape != (n + 1, nz)
        or T.shape != (n + 1, nz, nr)
        or np.any(np.diff(t) <= 0)
        or t[0] != 0
        or not np.isclose(t[-1], c.duration_s, rtol=0, atol=1e-8)
        or np.any(np.diff(rad, axis=0) < 0)
        or np.any(rad[-1] > c.interface_m - 0.08 * c.working_thickness_m)
        or not np.allclose(rad[0], c.initial_inner_radius_m)
        or not np.allclose(T[0], c.initial_temperature_k)
        or T.min()
        < min(c.initial_temperature_k, c.cold_bulk_k, c.hot_mean_k - c.hot_amplitude_k) - 1e-7
        or T.max()
        > max(c.initial_temperature_k, c.hot_mean_k + c.hot_amplitude_k + c.slag_extra_k) + 1e-7
    ):
        raise ValueError("invalid geometry/time/thermal domain")
    for key, shape in {
        "step_boundary_power_w": (n, nz, 2),
        "step_wear_rate_m_s": (n, nz, 2),
        "step_axial_power_w": (n, nz - 1),
        "step_hot_bulk_k": (n, nz),
        "step_hot_surface_k": (n, nz),
        "step_removed_volume_m3": (n, nz),
        "step_removed_energy_j": (n, nz),
        "step_removed_temperature_k": (n, nz),
        "energy_by_axial_cell_j": (n + 1, nz),
        "cumulative_hot_in_j": (n + 1, nz),
        "cumulative_cold_out_j": (n + 1, nz),
        "cumulative_axial_net_in_j": (n + 1, nz),
        "cumulative_removed_energy_j": (n + 1, nz),
    }.items():
        if a[key].shape != shape:
            raise ValueError(f"invalid dimensions: {key}")
    # Independent squared-radius geometry and explicit full shared-axial-face audit.
    edges = np.concatenate(
        (
            rad[..., None] + (c.interface_m - rad[..., None]) * np.arange(nw + 1) / nw,
            np.broadcast_to(
                np.linspace(c.interface_m, c.outer_radius_m, nb + 1)[1:], (n + 1, nz, nb)
            ),
        ),
        axis=-1,
    )
    sq = edges**2
    mid = (edges[..., :-1] + edges[..., 1:]) / 2
    V = np.pi * dz * np.diff(sq, axis=2)
    k = np.array([c.working_k_w_m_k] * nw + [c.backing_k_w_m_k] * nb)
    C = np.array([c.working_capacity_j_m3_k] * nw + [c.backing_capacity_j_m3_k] * nb)
    hot = np.zeros((n + 1, nz))
    cold = hot.copy()
    rem = hot.copy()
    axcum = hot.copy()
    dt = np.diff(t)
    z = (np.arange(nz) + 0.5) / nz
    profile = np.exp(-((z - c.slag_center_fraction) ** 2) / (2 * c.slag_sigma_fraction**2))
    resistance_left = np.log(mid[:-1] / edges[:-1, :, :-1]) / (2 * np.pi * dz * k)
    resistance_right = np.log(edges[:-1, :, 1:] / mid[:-1]) / (2 * np.pi * dz * k)
    film = 1 / (2 * np.pi * dz * rad[:-1] * c.hot_film_w_m2_k)
    cold_film = 1 / (2 * np.pi * dz * c.outer_radius_m * c.cold_film_w_m2_k)
    bath = (
        c.hot_mean_k
        + c.hot_amplitude_k * np.cos(2 * np.pi * t[:-1, None] / c.cycle_s)
        + c.slag_extra_k * profile
    )
    qh = (bath - T[:-1, :, 0]) / (film + resistance_left[:, :, 0])
    qc = (T[:-1, :, -1] - c.cold_bulk_k) / (cold_film + resistance_right[:, :, -1])
    surf = bath - qh * film
    chem = (
        c.chemical_activity
        * (1 + c.slag_activity_gain * profile)
        * c.corrosion_at_ref_m_s
        * np.exp(c.activation_j_mol / 8.31446261815324 * (1 / c.reference_temperature_k - 1 / surf))
    )
    abr = np.full((n, nz), c.abrasion_index * c.abrasion_rate_m_s)
    rv = np.pi * dz * np.diff(rad**2, axis=0)
    if not (
        np.allclose(bath, a["step_hot_bulk_k"])
        and np.allclose(surf, a["step_hot_surface_k"])
        and np.allclose(np.stack((qh, qc), -1), a["step_boundary_power_w"], rtol=1e-10, atol=1e-6)
        and np.allclose(np.stack((chem, abr), -1), a["step_wear_rate_m_s"], rtol=1e-9, atol=1e-15)
        and np.allclose(np.diff(rad, axis=0), (chem + abr) * dt[:, None], rtol=1e-8, atol=1e-12)
        and np.allclose(rv, a["step_removed_volume_m3"], rtol=1e-9, atol=1e-12)
        and np.all(
            np.diff(rad, axis=0) <= 0.25000001 * np.diff(edges[:-1], axis=2)[:, :, 0] + 1e-12
        )
    ):
        raise ValueError("native wear or radial boundary recurrence failed")
    resistance_ax = dz / 2 * (1 / k[:, None] + 1 / k[None, :])
    for j in range(n):
        tr = T[j]
        # Work in squared radius to avoid using solver's radial overlap implementation.
        s = sq[j]
        area = np.pi * np.maximum(
            0.0,
            np.minimum(s[:-1, 1:, None], s[1:, None, 1:])
            - np.maximum(s[:-1, :-1, None], s[1:, None, :-1]),
        )
        q = area * (tr[:-1, :, None] - tr[1:, None, :]) / resistance_ax
        if not np.allclose(q.sum(axis=(1, 2)), a["step_axial_power_w"][j], rtol=1e-9, atol=1e-7):
            raise ValueError("native axial shared-face recurrence failed")
        net = np.zeros_like(tr)
        net[:-1] -= q.sum(axis=2)
        net[1:] += q.sum(axis=1)
        ir = (tr[:, :-1] - tr[:, 1:]) / (resistance_right[j, :, :-1] + resistance_left[j, :, 1:])
        f = np.column_stack((qh[j], ir, qc[j]))
        after = tr + dt[j] * (f[:, :-1] - f[:, 1:] + net) / (V[j] * C)
        removed = rv[j] * C[0] * after[:, 0]
        weights = np.maximum(
            0.0,
            np.minimum(sq[j + 1, :, 1 : nw + 1, None], s[:, None, 1 : nw + 1])
            - np.maximum(sq[j + 1, :, :nw, None], s[:, None, :nw]),
        )
        expected = np.column_stack(
            (
                np.einsum("zij,zj->zi", weights, after[:, :nw])
                / np.diff(sq[j + 1, :, : nw + 1], axis=1),
                after[:, nw:],
            )
        )
        if not (
            np.allclose(after[:, 0], a["step_removed_temperature_k"][j], rtol=1e-10, atol=1e-7)
            and np.allclose(removed, a["step_removed_energy_j"][j], rtol=1e-10, atol=1e-5)
            and np.allclose(expected, T[j + 1], rtol=1e-9, atol=1e-7)
        ):
            raise ValueError("native receding enthalpy remap recurrence failed")
        hot[j + 1] = hot[j] + dt[j] * qh[j]
        cold[j + 1] = cold[j] + dt[j] * qc[j]
        rem[j + 1] = rem[j] + removed
        axcum[j + 1] = axcum[j] + dt[j] * net.sum(axis=1)
    E = (V * C * T).sum(axis=2)
    for key, val in (
        ("energy_by_axial_cell_j", E),
        ("cumulative_hot_in_j", hot),
        ("cumulative_cold_out_j", cold),
        ("cumulative_removed_energy_j", rem),
        ("cumulative_axial_net_in_j", axcum),
    ):
        if not np.allclose(a[key], val, rtol=1e-10, atol=1e-3):
            raise ValueError("native cumulative ledger mismatch")
    threshold = c.interface_m - c.threshold_remaining_fraction * c.working_thickness_m
    observed = (rad >= threshold).any(axis=0)
    event = np.full(nz, c.duration_s, dtype=float)
    for iz in np.flatnonzero(observed):
        ix = np.flatnonzero(rad[:, iz] >= threshold)[0]
        event[iz] = t[ix - 1] + (threshold - rad[ix - 1, iz]) * dt[ix - 1] / (
            rad[ix, iz] - rad[ix - 1, iz]
        )
    if not (
        np.array_equal(a["threshold_observed"], observed)
        and np.allclose(a["threshold_observation_time_s"], event, rtol=1e-9, atol=1e-6)
    ):
        raise ValueError("native threshold/censor mismatch")
    zz = np.broadcast_to((np.arange(nz) + 0.5)[:, None] * dz, (nz, nr))
    q0 = np.column_stack((mid[0].ravel(), np.zeros(nz * nr), zz.ravel()))
    q1 = np.column_stack((mid[-1].ravel(), np.zeros(nz * nr), zz.ravel()))
    target_expected = np.column_stack(
        (T[-1].ravel(), np.broadcast_to((rad[-1] - rad[0])[:, None], (nz, nr)).ravel())
    )
    if not (
        np.allclose(a["z_edges_m"], np.linspace(0, c.height_m, nz + 1))
        and np.allclose(a["initial_edges_m"], edges[0])
        and np.allclose(a["final_edges_m"], edges[-1])
        and np.allclose(a["lpm_query_m"], q0)
        and np.allclose(a["native_final_query_m"], q1)
        and np.allclose(a["lpm_target"], target_expected)
        and np.allclose(query, q0, rtol=1e-6, atol=1e-7)
        and np.allclose(target, target_expected, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native geometry/target mismatch")
    res = (E - E[0] - hot + cold + rem - axcum) / np.maximum(
        1.0, abs(E[0]) + abs(hot) + abs(cold) + abs(rem) + abs(axcum)
    )
    return float(
        max(np.max(abs(res)), np.max(abs(axcum.sum(axis=1))) / max(1.0, float(abs(E[0]).sum())))
    )


def audit_native_ledger(path, g, o, query, target):
    return audit_config(path, config_for(g, o), query, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Receding refractory radial-axial slag-line exposure",
        domain="civil steel refractory research",
        fields=FIELDS,
        field_scale=(1500.0, 0.03),
        characteristic_length_m=3.0,
        geometry_params={
            "initial_inner_radius_m": (1.2, 1.8),
            "working_thickness_m": (0.12, 0.18),
            "backing_thickness_m": (0.07, 0.11),
            "height_m": (0.8, 1.5),
        },
        operating_params={
            "hot_mean_k": (1450.0, 1600.0),
            "hot_amplitude_k": (100.0, 220.0),
            "cycle_s": (3000.0, 5000.0),
            "duration_s": (16000.0, 24000.0),
            "chemical_activity": (0.65, 1.3),
            "abrasion_index": (0.5, 1.5),
            "slag_center_fraction": (0.45, 0.75),
            "slag_extra_k": (35.0, 100.0),
            "slag_activity_gain": (0.5, 1.3),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle conservative nonmatching annular r-z FV",
            "implements": "solver",
            "provenance": "Actual nonuniform wear surface and axial energy shared faces, independently replayed moving annular volumes",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        mesh, q, t = native_fields(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=mesh.points, normals=mesh.normals, query=q, target=t)

    return p, simulate
