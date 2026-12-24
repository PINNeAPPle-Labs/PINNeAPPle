"""Native deposited multipass enthalpy and section-fibre LPM with independent replay."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from pinneapple_simulation.metallurgy.deposited_welding import (
    DepositedWeldingConfig,
    solve_deposited_welding,
)

from .industrial_geometry import validate_hex

CASE_NAME = "multipass_welding_deposited"
FIELDS = {
    "peak_temperature_k": "K",
    "above_threshold_s": "s",
    "peak_liquid_fraction": "1",
    "section_sigma_xx_pa": "Pa",
    "accumulated_plastic_strain": "1",
}


def config_for(g, o):
    return DepositedWeldingConfig(**g, **o)


def active_mesh(axes, active):
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    ids = np.arange(np.prod(grid.shape[:3])).reshape(grid.shape[:3])
    cells = []
    for i, j, k in np.argwhere(active):
        cells.append(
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
        )
    cells = np.asarray(cells)
    used, remap = np.unique(cells, return_inverse=True)
    return validate_hex(grid.reshape(-1, 3)[used], remap.reshape(-1, 8))


def archive_fields(r, path):
    final = r.active[-1]
    q = r.coordinates_m[final]
    y = np.column_stack(
        (
            r.peak_temperature_k[final],
            r.above_threshold_s[final],
            r.peak_liquid_fraction[final],
            r.axial_stress_pa[-1][final],
            r.accumulated_plastic_strain[-1][final],
        )
    )
    data = {k: v for k, v in vars(r).items() if k not in {"config", "axes_m", "activation_time_s"}}
    # -1 sentinel explicitly means outside prescribed final geometry.
    np.savez_compressed(
        path,
        **data,
        activation_time_s=np.where(np.isfinite(r.activation_time_s), r.activation_time_s, -1.0),
        x_edges_m=r.axes_m[0],
        y_edges_m=r.axes_m[1],
        z_edges_m=r.axes_m[2],
        lpm_query_m=q,
        lpm_target=y,
    )
    return q, y


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_deposited_welding(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = active_mesh(r.axes_m, r.active[-1])
    mesh.export(folder)
    active_mesh(r.axes_m, r.active[0]).export(folder / "initial_plate")
    q, y = archive_fields(r, folder / "native_fields.npz")
    if not np.allclose(mesh.nodes[mesh.cells].mean(axis=1), q, rtol=0, atol=1e-12):
        raise ValueError("prescribed active-cell geometry mismatch")
    if not np.allclose(mesh.volumes, r.cell_volume_m3[r.active[-1]], rtol=1e-10, atol=1e-14):
        raise ValueError("active-cell volume mismatch")
    meta = {
        "solver": "PINNeAPPle activated 3D FV enthalpy and weighted solid sectional fibres",
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "query_semantics": "Prescribed final deposited-geometry cells known from inputs, not predicted shape. Section-fibre axial stress only.",
        "history_semantics": "Thermal peak and exposure integrate all native thermal steps; phase fraction from effective latent law.",
        "limitations": r.diagnostics()["limitations"],
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, y


def audit_config(path, c, query, target):
    """Replay every step using independent directional stencil and CDF source;
    independently return-map each section using the archived generalized strain.
    """
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("nonfinite native evidence")
    axes = tuple(a[f"{k}_edges_m"] for k in "xyz")
    x, y, z = axes
    dx, dy, dz = map(np.diff, axes)
    end, side = c.end_cells, (c.ny - c.passes * c.track_cells) // 2
    y0 = (c.width_m - c.passes * c.pass_spacing_m) / 2
    expected_axes = (
        np.r_[
            np.linspace(0, c.margin_m, end, endpoint=False),
            np.linspace(c.margin_m, c.length_m - c.margin_m, c.nx - 2 * end, endpoint=False),
            np.linspace(c.length_m - c.margin_m, c.length_m, end + 1),
        ],
        np.r_[
            np.linspace(0, y0, side, endpoint=False),
            np.linspace(y0, c.width_m - y0, c.passes * c.track_cells, endpoint=False),
            np.linspace(c.width_m - y0, c.width_m, side + 1),
        ],
        np.r_[
            np.linspace(0, c.thickness_m, c.nz, endpoint=False),
            np.linspace(c.thickness_m, c.thickness_m + c.bead_height_m, c.bead_layers + 1),
        ],
    )
    if not all(
        np.allclose(e, f, rtol=0, atol=1e-12) for e, f in zip(axes, expected_axes, strict=True)
    ):
        raise ValueError("native deposition mesh mismatch")
    shape = (c.nx, c.ny, c.nz + c.bead_layers)
    activation = np.full(shape, -1.0)
    activation[:, :, : c.nz] = 0.0
    duration = (c.length_m - 2 * c.margin_m) / c.speed_m_s
    for p in range(c.passes):
        for i in range(end, c.nx - end):
            entering = x[i] if p % 2 == 0 else x[i + 1]
            travel = entering - c.margin_m if p % 2 == 0 else c.length_m - c.margin_m - entering
            activation[i, side + p * c.track_cells : side + (p + 1) * c.track_cells, c.nz :] = (
                p * (duration + c.interpass_s) + travel / c.speed_m_s
            )
    if not np.allclose(a["activation_time_s"], activation, rtol=0, atol=1e-10):
        raise ValueError("native activation schedule mismatch")
    mt = a["time_s"]
    tt = a["thermal_step_time_s"]
    n = len(tt) - 1
    dt = np.diff(tt)
    mid = (tt[:-1] + tt[1:]) / 2
    for key in (
        "temperature_k",
        "active",
        "axial_stress_pa",
        "plastic_strain",
        "accumulated_plastic_strain",
        "free_strain",
        "reset_reference",
    ):
        if a[key].shape != (len(mt), *shape):
            raise ValueError("native snapshot dimensions")
    if (
        np.any(dt <= 0)
        or np.any(np.diff(mt) <= 0)
        or tt[0] != 0
        or mt[0] != 0
        or not np.isclose(mt[-1], c.duration_s, rtol=0, atol=1e-8)
        or not np.isclose(tt[-1], mt[-1], rtol=0, atol=1e-8)
        or a["section_beta"].shape != (len(mt), c.nx, 3)
    ):
        raise ValueError("native thermal/mechanical time mismatch")
    ids = np.searchsorted(tt, mt - 1e-10)
    if not np.allclose(tt[ids], mt, rtol=0, atol=1e-8):
        raise ValueError("missing mechanical sample")
    sample = {int(v): i for i, v in enumerate(ids)}
    pid = np.full(n, -1)
    centers = np.zeros((n, 3))
    for p in range(c.passes):
        start = p * (duration + c.interpass_s)
        m = (mid >= start) & (mid < start + duration)
        pid[m] = p
        q = (mid[m] - start) / duration
        centers[m, 0] = c.margin_m + (c.length_m - 2 * c.margin_m) * (q if p % 2 == 0 else 1 - q)
        centers[m, 1] = c.width_m / 2 + (p - (c.passes - 1) / 2) * c.pass_spacing_m
        centers[m, 2] = z[-1]
        if not np.isclose(dt[m].sum(), duration, rtol=0, atol=1e-8):
            raise ValueError("wrong absorbed pass duration")
    source = np.where(pid >= 0, c.electrical_power_w * c.absorption, 0.0)
    if not (
        np.array_equal(pid, a["thermal_pass_id"])
        and np.allclose(centers, a["source_center_m"], rtol=0, atol=1e-10)
        and np.allclose(source, a["source_power_w"], rtol=1e-12, atol=1e-8)
    ):
        raise ValueError("native moving source mismatch")
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    mass = c.density_kg_m3 * vol

    def liquid(T):
        return np.where(
            T <= c.solidus_limit_k,
            0.0,
            np.where(
                T >= c.liquidus_k, 1.0, (T - c.solidus_limit_k) / (c.liquidus_k - c.solidus_limit_k)
            ),
        )

    def enth(T):
        return c.cp_j_kg_k * T + c.latent_heat_j_kg * liquid(T)

    def inv(H):
        hs = c.cp_j_kg_k * c.solidus_limit_k
        hl = c.cp_j_kg_k * c.liquidus_k + c.latent_heat_j_kg
        return np.where(
            H < hs,
            H / c.cp_j_kg_k,
            np.where(
                H > hl,
                (H - c.latent_heat_j_kg) / c.cp_j_kg_k,
                c.solidus_limit_k
                + (H - hs)
                / (c.cp_j_kg_k + c.latent_heat_j_kg / (c.liquidus_k - c.solidus_limit_k)),
            ),
        )

    # Independent direction stencil: for each active cell, compare its neighbor.
    stencils = []
    for axis, d in enumerate((dx, dy, dz)):
        d3 = d.reshape([len(d) if i == axis else 1 for i in range(3)])
        area = vol / d3
        film = c.film_w_m2_k * area / (1 + c.film_w_m2_k * d3 / (2 * c.conductivity_w_m_k))
        for direction in (-1, 1):
            # roll by -direction to retrieve the neighbor.
            dn = np.roll(d, -direction).reshape(d3.shape)
            conduct = 2 * c.conductivity_w_m_k * area / (d3 + dn)
            border = [slice(None)] * 3
            border[axis] = 0 if direction < 0 else -1
            stencils.append((axis, direction, tuple(border), conduct, film))
    active = np.zeros(shape, dtype=bool)
    active[:, :, : c.nz] = True
    T = np.full(shape, c.ambient_k)
    H = enth(T)
    peak = np.where(active, T, 0.0)
    peak_l = np.zeros(shape)
    above = np.zeros(shape)
    prevsolid = active.copy()
    reset = [np.zeros(shape, dtype=bool)]
    E = [float((mass * H * active).sum())]
    inflow = outflow = added = 0.0
    res = [0.0]
    if not np.array_equal(a["active"][0], active) or not np.allclose(a["temperature_k"][0], T):
        raise ValueError("invalid initial active material")
    for i, delt in enumerate(dt):
        newly = (~active) & (activation >= 0) & (activation <= tt[i] + 1e-10)
        active |= newly
        T[newly] = c.deposition_temperature_k
        H[newly] = enth(c.deposition_temperature_k)
        dm = float(mass[newly].sum())
        de = float((mass[newly] * H[newly]).sum())
        if not np.isclose(dm, a["deposited_mass_kg"][i], rtol=1e-10, atol=1e-12) or not np.isclose(
            de, a["deposited_energy_j"][i], rtol=1e-10, atol=1e-8
        ):
            raise ValueError("deposition mass/enthalpy mismatch")
        dQ = np.zeros(shape)
        wt = []
        wg = []
        for axis, direction, border, conduct, film in stencils:
            neighbor = np.roll(active, -direction, axis=axis)
            neighbor[border] = False
            nt = np.roll(T, -direction, axis=axis)
            internal = active & neighbor
            exposed = active & ~neighbor
            dQ += conduct * (nt - T) * internal - film * (T - c.ambient_k) * exposed
            wt.append(float((film * T * exposed).sum()))
            wg.append(float((film * exposed).sum()))
        wall = np.array(wt) - c.ambient_k * np.array(wg)
        if not (
            np.allclose(wall, a["wall_power_w"][i], rtol=1e-10, atol=1e-6)
            and np.allclose(wt, a["wall_weighted_temperature_w"][i], rtol=1e-10, atol=1e-6)
            and np.allclose(wg, a["wall_conductance_w_k"][i], rtol=1e-10, atol=1e-10)
        ):
            raise ValueError("independent exposed-face power recurrence mismatch")
        if pid[i] >= 0:
            raw = [
                np.diff(ndtr((edge - pos) / sigma))
                for edge, pos, sigma in zip(
                    axes,
                    centers[i],
                    (c.source_sigma_x_m, c.source_sigma_y_m, c.source_sigma_z_m),
                    strict=True,
                )
            ]
            W = np.einsum("i,j,k->ijk", *raw) * active
            dQ += source[i] * W / W.sum()
        old = T.copy()
        H[active] += delt * dQ[active] / mass[active]
        T[active] = inv(H[active])
        prevsolid &= active & (old < c.solidus_limit_k) & (T < c.solidus_limit_k)
        peak = np.maximum(peak, np.where(active, np.maximum(old, T), 0.0))
        peak_l = np.maximum(peak_l, np.where(active, liquid(np.maximum(old, T)), 0.0))
        f = np.zeros(shape)
        both = active & (np.minimum(old, T) >= c.hazard_threshold_k)
        f[both] = 1
        cross = (
            active
            & (np.minimum(old, T) < c.hazard_threshold_k)
            & (np.maximum(old, T) >= c.hazard_threshold_k)
        )
        f[cross] = (np.maximum(old, T)[cross] - c.hazard_threshold_k) / np.abs(old - T)[cross]
        above += delt * f
        inflow += delt * source[i]
        outflow += delt * wall.sum()
        added += de
        if i + 1 in sample:
            j = sample[i + 1]
            if not np.array_equal(active, a["active"][j]) or not np.allclose(
                T, a["temperature_k"][j], rtol=1e-10, atol=1e-6
            ):
                raise ValueError("native thermal/activation recurrence mismatch")
            solid = active & (T < c.solidus_limit_k)
            reset.append(solid & ~prevsolid)
            prevsolid = solid
            E.append(float((mass * H * active).sum()))
            res.append(
                (E[-1] - E[0] - inflow - added + outflow)
                / max(1.0, abs(E[0]) + abs(inflow) + abs(added) + abs(outflow))
            )
    if not np.array_equal(active, activation >= 0) or not np.array_equal(
        reset, a["reset_reference"]
    ):
        raise ValueError("solid-reference reset or final activation mismatch")
    if not (
        np.allclose(E, a["total_energy_j"], rtol=1e-10, atol=1e-5)
        and np.allclose(peak, a["peak_temperature_k"], rtol=1e-10, atol=1e-6)
        and np.allclose(peak_l, a["peak_liquid_fraction"], rtol=1e-9, atol=1e-7)
        and np.allclose(above, a["above_threshold_s"], rtol=1e-9, atol=1e-7)
    ):
        raise ValueError("thermal storage/peak/phase/exposure recurrence mismatch")
    # Independent weighted incremental mechanics; use exact reset map from the thermal replay.
    yc = (y[:-1] + y[1:]) / 2
    zc = (z[:-1] + z[1:]) / 2
    Y, Z = np.meshgrid(yc, zc, indexing="ij")
    B = np.stack((np.ones_like(Y), 2 * Y / c.width_m - 1, 2 * Z / z[-1] - 1), -1).reshape(-1, 3)
    area = (dy[:, None] * dz[None, :]).ravel()
    TS = a["temperature_k"].reshape(len(mt), c.nx, -1)
    solid = a["active"].reshape(TS.shape) & (TS < c.solidus_limit_k)
    ep, acc, free, sigma = [
        a[k].reshape(TS.shape)
        for k in ("plastic_strain", "accumulated_plastic_strain", "free_strain", "axial_stress_pa")
    ]
    beta = a["section_beta"]
    reset = np.asarray(reset).reshape(TS.shape)
    if not all(np.allclose(v[0], 0) for v in (ep, acc, free, sigma, beta)):
        raise ValueError("invalid initial section state")
    for i in range(1, len(mt)):
        thermal = c.expansion_k_inv * (TS[i] - c.ambient_k)
        fr = np.where(reset[i], beta[i - 1] @ B.T - thermal, free[i - 1])
        pe = np.where(solid[i] & ~reset[i], ep[i - 1], 0.0)
        ac = np.where(solid[i] & ~reset[i], acc[i - 1], 0.0)
        theta = np.clip((TS[i] - c.ambient_k) / (c.solidus_limit_k - c.ambient_k), 0, 1)
        rigidity = c.young_pa * (1 - (1 - c.hot_modulus_fraction) * theta)
        flow = c.yield_ambient_pa * (1 - (1 - c.hot_yield_fraction) * theta) + c.hardening_pa * ac
        trial = rigidity * (beta[i] @ B.T - thermal - fr - pe)
        gamma = np.where(
            solid[i], np.maximum(0.0, abs(trial) - flow) / (rigidity + c.hardening_pa), 0.0
        )
        expected_sigma = np.where(solid[i], trial - rigidity * np.sign(trial) * gamma, 0.0)
        if not (
            np.allclose(fr, free[i], rtol=1e-10, atol=1e-12)
            and np.allclose(pe + np.sign(trial) * gamma, ep[i], rtol=1e-10, atol=1e-12)
            and np.allclose(ac + gamma, acc[i], rtol=1e-10, atol=1e-12)
            and np.allclose(expected_sigma, sigma[i], rtol=1e-10, atol=1e-3)
        ):
            raise ValueError("independent solid fibre recurrence mismatch")
    resultants = np.max(abs((sigma * area) @ B)) / (area.sum() * c.yield_ambient_pa)
    q = np.stack(np.meshgrid(*[(edge[:-1] + edge[1:]) / 2 for edge in axes], indexing="ij"), -1)[
        active
    ]
    expected = np.column_stack(
        (
            peak[active],
            above[active],
            peak_l[active],
            a["axial_stress_pa"][-1][active],
            a["accumulated_plastic_strain"][-1][active],
        )
    )
    if not (
        np.allclose(a["lpm_query_m"], q, rtol=0, atol=1e-12)
        and np.allclose(a["lpm_target"], expected, rtol=1e-9, atol=1e-6)
        and np.allclose(query, q, rtol=1e-6, atol=1e-8)
        and np.allclose(target, expected, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native final active target mismatch")
    return float(max(abs(np.asarray(res)))), float(resultants)


def audit_native(path, g, o, query, target):
    return audit_config(path, config_for(g, o), query, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Activated multiple filler ribbons with latent heat and sectional response",
        domain="civil welding research",
        fields=FIELDS,
        field_scale=(1800.0, 40.0, 1.0, 300e6, 0.02),
        characteristic_length_m=0.2,
        geometry_params={
            "length_m": (0.16, 0.20),
            "width_m": (0.07, 0.09),
            "thickness_m": (0.007, 0.009),
            "bead_height_m": (0.0025, 0.003),
        },
        operating_params={
            "electrical_power_w": (2300.0, 2800.0),
            "speed_m_s": (0.005, 0.0065),
            "interpass_s": (12.0, 25.0),
            "pass_spacing_m": (0.009, 0.012),
            "cooling_s": (750.0, 1100.0),
            "deposition_temperature_k": (1350.0, 1500.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle activated enthalpy FV and weighted sectional fibres",
            "implements": "solver",
            "provenance": "Prescribed actual deposition mesh and independently replayed thermal/section recurrence",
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
