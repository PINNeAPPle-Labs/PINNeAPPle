"""Native multipass solid-state thermal/longitudinal sectional stress LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from pinneapple_simulation.metallurgy.multipass_welding import (
    LIMITATIONS,
    WeldingConfig,
    solve_multipass_welding,
)

from .industrial_geometry import validate_hex

CASE_NAME = "multipass_welding_section"
FIELDS = {
    "peak_temperature_k": "K",
    "above_threshold_s": "s",
    "section_sigma_xx_pa": "Pa",
    "accumulated_plastic_strain": "1",
}


def config_for(g, o):
    return WeldingConfig(**g, **o)


def brick(axes):
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    ids = np.arange(np.prod(grid.shape[:3])).reshape(grid.shape[:3])
    nx, ny, nz = np.asarray(ids.shape) - 1
    cells = [
        [
            ids[i, j, k],
            ids[i + 1, j, k],
            ids[i + 1, j + 1, k],
            ids[i, j + 1, k],
            ids[i, j, k + 1],
            ids[i + 1, j, k + 1],
            ids[i + 1, j + 1, k + 1],
            ids[i, j + 1, k + 1],
        ]
        for i in range(nx)
        for j in range(ny)
        for k in range(nz)
    ]
    return validate_hex(grid.reshape(-1, 3), cells)


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_multipass_welding(c)
    mesh = brick(r.axes_m)
    query = r.coordinates_m.reshape(-1, 3)
    if not np.allclose(mesh.nodes[mesh.cells].mean(axis=1), query, rtol=0, atol=1e-12):
        raise ValueError("native spatial query and mesh mismatch")
    target = np.column_stack(
        (
            r.peak_temperature_k.ravel(),
            r.above_threshold_s.ravel(),
            r.axial_stress_pa[-1].ravel(),
            r.accumulated_plastic_strain[-1].ravel(),
        )
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh.export(folder)
    np.savez_compressed(
        folder / "native_fields.npz",
        x_edges_m=r.axes_m[0],
        y_edges_m=r.axes_m[1],
        z_edges_m=r.axes_m[2],
        time_s=r.time_s,
        temperature_k=r.temperature_k,
        axial_stress_pa=r.axial_stress_pa,
        plastic_strain=r.plastic_strain,
        accumulated_plastic_strain=r.accumulated_plastic_strain,
        section_beta=r.section_beta,
        thermal_step_time_s=r.thermal_step_time_s,
        thermal_pass_id=r.thermal_pass_id,
        thermal_source_center_m=r.thermal_source_center_m,
        thermal_source_power_w=r.thermal_source_power_w,
        thermal_boundary_temperature_sums_k=r.thermal_boundary_temperature_sums_k,
        thermal_boundary_power_w=r.thermal_boundary_power_w,
        peak_temperature_k=r.peak_temperature_k,
        above_threshold_s=r.above_threshold_s,
        total_energy_j=r.total_energy_j,
        relative_energy_residual=r.relative_energy_residual,
        peak_native_temperature_k=r.peak_native_temperature_k,
        lpm_query_m=query,
        lpm_target=target,
    )
    meta = {
        "solver": "PINNeAPPle 3-D FV thermal and longitudinal sectional thermo-elastoplastic update",
        "solver_module": "pinneapple_simulation.metallurgy.multipass_welding",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "query_semantics": "Actual cell locations; stress is reduced axial section-fibre component only, not full 3-D tensor",
        "source_semantics": "Integrated finite-domain Gaussian normalized to absorbed power; alternating travel and interpass delay; fixed bonded plate",
        "history_semantics": "Peak/above-threshold descriptors use recorded mechanical snapshots and linear crossing; not metallurgical HAZ identification",
        "limitations": LIMITATIONS,
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, query, target


def audit_native(path, g, o, query, target):
    """Independent thermal replay, section recurrence and target alignment."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as d:
        data = dict(d)
    names = (
        "x_edges_m",
        "y_edges_m",
        "z_edges_m",
        "time_s",
        "temperature_k",
        "axial_stress_pa",
        "plastic_strain",
        "accumulated_plastic_strain",
        "section_beta",
        "thermal_step_time_s",
        "thermal_pass_id",
        "thermal_source_center_m",
        "thermal_source_power_w",
        "thermal_boundary_temperature_sums_k",
        "thermal_boundary_power_w",
        "peak_temperature_k",
        "above_threshold_s",
        "total_energy_j",
        "peak_native_temperature_k",
        "lpm_query_m",
        "lpm_target",
    )
    if any(n not in data or not np.isfinite(data[n]).all() for n in names):
        raise ValueError("missing/nonfinite native welding evidence")
    axes = tuple(data[f"{a}_edges_m"] for a in "xyz")
    if not all(
        np.array_equal(ax, np.linspace(0, length, n + 1))
        for ax, length, n in zip(
            axes, (c.length_m, c.width_m, c.thickness_m), (c.nx, c.ny, c.nz), strict=True
        )
    ):
        raise ValueError("native mesh mismatch")
    time, tt = data["time_s"], data["thermal_step_time_s"]
    pid, centers, raw_source = (
        data["thermal_pass_id"],
        data["thermal_source_center_m"],
        data["thermal_source_power_w"],
    )
    sums, wall = data["thermal_boundary_temperature_sums_k"], data["thermal_boundary_power_w"]
    n = len(tt) - 1
    shape = (len(time), c.nx, c.ny, c.nz)
    Tseries, stress, plastic, acc, beta = (
        data[x]
        for x in (
            "temperature_k",
            "axial_stress_pa",
            "plastic_strain",
            "accumulated_plastic_strain",
            "section_beta",
        )
    )
    if (
        not all(a.shape == shape for a in (Tseries, stress, plastic, acc))
        or beta.shape != (len(time), c.nx, 3)
        or pid.shape != (n,)
        or centers.shape != (n, 3)
        or raw_source.shape != (n,)
        or sums.shape != (n, 6)
        or wall.shape != (n, 6)
        or np.any(np.diff(tt) <= 0)
        or np.any(np.diff(time) <= 0)
        or tt[0] != 0
        or time[0] != 0
        or not np.isclose(tt[-1], c.duration_s, rtol=0, atol=1e-8)
        or not np.isclose(time[-1], tt[-1], atol=1e-8, rtol=0)
    ):
        raise ValueError("native history shape/time invalid")
    idx = np.searchsorted(tt, time - 1e-10)
    if not np.allclose(tt[idx], time, rtol=0, atol=1e-8):
        raise ValueError("mechanical snapshot mismatch")
    dt = np.diff(tt)
    mid = 0.5 * (tt[1:] + tt[:-1])
    duration = (c.length_m - 2 * c.margin_m) / c.speed_m_s
    expected_pid = np.full(n, -1)
    expected_centers = np.zeros((n, 3))
    for p in range(c.passes):
        start = p * (duration + c.interpass_s)
        m = (mid >= start) & (mid < start + duration)
        expected_pid[m] = p
        f = (mid[m] - start) / duration
        expected_centers[m, 0] = c.margin_m + (c.length_m - 2 * c.margin_m) * (
            f if p % 2 == 0 else 1 - f
        )
        expected_centers[m, 1] = c.width_m / 2 + (p - (c.passes - 1) / 2) * c.pass_spacing_m
        expected_centers[m, 2] = c.thickness_m
        if not np.isclose(dt[m].sum(), duration, rtol=0, atol=1e-8):
            raise ValueError("native pass duration mismatch")
    source = np.where(expected_pid >= 0, c.electrical_power_w * c.absorption, 0.0)
    if (
        not np.array_equal(pid, expected_pid)
        or not np.allclose(centers, expected_centers, rtol=0, atol=1e-10)
        or not np.allclose(raw_source, source, rtol=1e-12, atol=1e-8)
    ):
        raise ValueError("native heat source trajectory or normalization mismatch")
    dx, dy, dz = [a[1] - a[0] for a in axes]
    capacity = c.density_kg_m3 * c.cp_j_kg_k * dx * dy * dz
    G = (
        c.conductivity_w_m_k * dy * dz / dx,
        c.conductivity_w_m_k * dx * dz / dy,
        c.conductivity_w_m_k * dx * dy / dz,
    )
    films = (
        c.film_w_m2_k
        * np.array([dy * dz, dx * dz, dx * dy])
        / (1 + c.film_w_m2_k * np.array([dx, dy, dz]) / (2 * c.conductivity_w_m_k))
    )
    facecount = np.repeat([c.ny * c.nz, c.nx * c.nz, c.nx * c.ny], 2)
    rebuilt_wall = (sums - facecount * c.ambient_k) * np.repeat(films, 2)
    if not np.allclose(wall, rebuilt_wall, rtol=1e-10, atol=1e-7):
        raise ValueError("native boundary heat powers mismatch")
    # Independently replay full thermal recurrence using CDF Gaussian cell integrals.
    T = np.full(shape[1:], c.ambient_k)
    snapshots = {int(k): i for i, k in enumerate(idx)}
    peak = float(T.max())
    if not np.array_equal(Tseries[0], T):
        raise ValueError("native initial temperature mismatch")
    for i, delt in enumerate(dt):
        replay_sums = np.array(
            [
                T[0].sum(),
                T[-1].sum(),
                T[:, 0].sum(),
                T[:, -1].sum(),
                T[:, :, 0].sum(),
                T[:, :, -1].sum(),
            ]
        )
        if not np.allclose(replay_sums, sums[i], rtol=1e-11, atol=1e-6):
            raise ValueError("native boundary-temperature recurrence mismatch")
        power = np.zeros_like(T)
        for axis in range(3):
            power += G[axis] * np.diff(
                np.pad(np.diff(T, axis=axis), [(1, 1) if j == axis else (0, 0) for j in range(3)]),
                axis=axis,
            )
            lo = [slice(None)] * 3
            hi = lo.copy()
            lo[axis] = 0
            hi[axis] = -1
            power[tuple(lo)] -= films[axis] * (T[tuple(lo)] - c.ambient_k)
            power[tuple(hi)] -= films[axis] * (T[tuple(hi)] - c.ambient_k)
        if pid[i] >= 0:
            raw = [
                np.diff(ndtr((ax - pos) / sig))
                for ax, pos, sig in zip(
                    axes,
                    centers[i],
                    (c.source_sigma_x_m, c.source_sigma_y_m, c.source_sigma_z_m),
                    strict=True,
                )
            ]
            W = np.einsum("i,j,k->ijk", *raw)
            power += source[i] * W / W.sum()
        T += delt * power / capacity
        if T.max() >= c.solidus_limit_k or T.min() < c.ambient_k - 1e-8:
            raise ValueError("native thermal replay outside domain")
        peak = max(peak, float(T.max()))
        if i + 1 in snapshots and not np.allclose(
            T, Tseries[snapshots[i + 1]], rtol=1e-11, atol=1e-7
        ):
            raise ValueError("native temperature recurrence mismatch")
    if not np.isclose(peak, float(data["peak_native_temperature_k"]), rtol=1e-11, atol=1e-7):
        raise ValueError("native thermal peak mismatch")
    energy = capacity * Tseries.sum(axis=(1, 2, 3))
    ein = np.r_[0.0, np.cumsum(dt * source)][idx]
    eout = np.r_[0.0, np.cumsum(dt * rebuilt_wall.sum(axis=1))][idx]
    if not np.allclose(data["total_energy_j"], energy, rtol=1e-12, atol=1e-5):
        raise ValueError("native storage mismatch")
    relative = (energy - energy[0] - ein + eout) / np.maximum(
        1.0, abs(energy[0]) + abs(ein) + abs(eout)
    )
    # Reconstruct each section-fibre return map based on archived generalized strain.
    Y, Z = np.meshgrid(
        2 * (np.arange(c.ny) + 0.5) / c.ny - 1,
        2 * (np.arange(c.nz) + 0.5) / c.nz - 1,
        indexing="ij",
    )
    B = np.stack((np.ones_like(Y), Y, Z), axis=-1).reshape(-1, 3)
    strain = np.einsum("tij,kj->tik", beta, B)
    thermal = c.expansion_k_inv * (Tseries.reshape(len(time), c.nx, -1) - c.ambient_k)
    ep, ac, sig = [a.reshape(len(time), c.nx, -1) for a in (plastic, acc, stress)]
    trial = c.young_pa * (strain[1:] - thermal[1:] - ep[:-1])
    flow = (
        c.yield_ambient_pa
        * (
            1
            - (1 - c.hot_yield_fraction)
            * (Tseries[1:].reshape(len(time) - 1, c.nx, -1) - c.ambient_k)
            / (c.solidus_limit_k - c.ambient_k)
        )
        + c.hardening_pa * ac[:-1]
    )
    delta = np.maximum(0.0, np.abs(trial) - flow) / (c.young_pa + c.hardening_pa)
    expected_sigma = trial - c.young_pa * np.sign(trial) * delta
    if (
        not all(np.allclose(a[0], 0.0) for a in (ep, ac, sig, beta))
        or np.any(np.diff(ac, axis=0) < -1e-12)
        or not np.allclose(ac[1:], ac[:-1] + delta, rtol=1e-10, atol=1e-12)
        or not np.allclose(ep[1:], ep[:-1] + np.sign(trial) * delta, rtol=1e-10, atol=1e-12)
        or not np.allclose(sig[1:], expected_sigma, rtol=1e-10, atol=1e-3)
    ):
        raise ValueError("native plastic return-map recurrence failed")
    resultants = float(np.max(np.abs(sig @ B)) / (B.shape[0] * c.yield_ambient_pa))
    a, b = Tseries[:-1], Tseries[1:]
    f = np.ones_like(a)
    f[np.maximum(a, b) < c.hazard_threshold_k] = 0.0
    cross = (np.minimum(a, b) < c.hazard_threshold_k) & (np.maximum(a, b) >= c.hazard_threshold_k)
    f[cross] = (np.maximum(a, b)[cross] - c.hazard_threshold_k) / np.abs(a - b)[cross]
    above = (f * np.diff(time)[:, None, None, None]).sum(axis=0)
    pk = Tseries.max(axis=0)
    if not np.allclose(above, data["above_threshold_s"], rtol=1e-10, atol=1e-8) or not np.allclose(
        pk, data["peak_temperature_k"], rtol=1e-12, atol=1e-8
    ):
        raise ValueError("native thermal descriptor mismatch")
    xyz = np.stack(
        np.meshgrid(*[(ax[:-1] + ax[1:]) / 2 for ax in axes], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    expected = np.column_stack((pk.ravel(), above.ravel(), stress[-1].ravel(), acc[-1].ravel()))
    if (
        not np.allclose(data["lpm_query_m"], xyz, rtol=0, atol=1e-12)
        or not np.allclose(data["lpm_target"], expected, rtol=0, atol=1e-8)
        or not np.allclose(query, xyz, rtol=1e-6, atol=1e-8)
        or not np.allclose(target, expected, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native final target and query alignment failed")
    return float(np.max(np.abs(relative))), resultants


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Multipass moving heat-source and longitudinal section plasticity",
        domain="civil metallurgical manufacture / welding research",
        fields=FIELDS,
        field_scale=(1200.0, 30.0, 300e6, 0.01),
        characteristic_length_m=0.2,
        geometry_params={
            "length_m": (0.16, 0.20),
            "width_m": (0.07, 0.09),
            "thickness_m": (0.007, 0.010),
        },
        operating_params={
            "electrical_power_w": (3000.0, 4000.0),
            "speed_m_s": (0.004, 0.007),
            "interpass_s": (10.0, 25.0),
            "pass_spacing_m": (0.007, 0.013),
            "cooling_s": (1400.0, 1750.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle 3-D FV thermal and reduced uniaxial section elastoplastic response",
            "implements": "solver",
            "provenance": "Actual native cell fields and independently reconstructed thermal and section recurrence",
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
