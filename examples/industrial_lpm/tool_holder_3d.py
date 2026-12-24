"""Actual solid insert/holder mesh, local wear archive and independent cell replay."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.machining_wear import CHANNELS
from pinneapple_simulation.metallurgy.tool_holder_3d import (
    ToolHolderConfig,
    solve_tool_holder,
    tool_observations,
)

from .industrial_geometry import validate_hex

CASE_NAME = "machining_tool_holder_3d"
FIELDS = {
    "temperature_k": "K",
    "peak_temperature_k": "K",
    "wear_depth_m": "m",
    "holder_temperature_k": "K",
}


def config_for(g, o):
    return ToolHolderConfig(**g, **o)


def centers(axes):
    return np.stack(np.meshgrid(*[(a[:-1] + a[1:]) / 2 for a in axes], indexing="ij"), axis=-1)


def assembly(ia, ha):
    allnodes = []
    cells = []
    for axes in (ia, ha):
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        idx = np.arange(np.prod(grid.shape[:3])).reshape(grid.shape[:3]) + len(allnodes)
        allnodes.extend(grid.reshape(-1, 3).tolist())
        for i, j, k in np.ndindex(*(np.array(idx.shape) - 1)):
            cells.append(
                [
                    idx[i, j, k],
                    idx[i + 1, j, k],
                    idx[i + 1, j + 1, k],
                    idx[i, j + 1, k],
                    idx[i, j, k + 1],
                    idx[i + 1, j, k + 1],
                    idx[i + 1, j + 1, k + 1],
                    idx[i, j + 1, k + 1],
                ]
            )
    nodes, remap = np.unique(np.round(allnodes, 15), axis=0, return_inverse=True)
    return validate_hex(nodes, remap[np.asarray(cells)])


def archive_fields(r, path):
    ia, ha = r.insert_axes_m, r.holder_axes_m
    q = np.vstack((centers(ia).reshape(-1, 3), centers(ha).reshape(-1, 3)))
    ti, th = r.insert_temperature_k, r.holder_temperature_k
    vol = (
        np.diff(ha[0])[:, None, None]
        * np.diff(ha[1])[None, :, None]
        * np.diff(ha[2])[None, None, :]
    )
    hm = float(np.average(th[-1], weights=vol))
    y = np.column_stack(
        (
            np.r_[ti[-1].ravel(), th[-1].ravel()],
            np.r_[ti.max(axis=0).ravel(), th.max(axis=0).ravel()],
            np.full(len(q), r.wear_depth_m[-1]),
            np.full(len(q), hm),
        )
    )
    data = {
        k: v for k, v in vars(r).items() if k not in {"config", "insert_axes_m", "holder_axes_m"}
    }
    i, j = r.sensor_indices
    np.savez_compressed(
        path,
        **data,
        **{f"insert_{k}_edges_m": a for k, a in zip("xyz", ia, strict=True)},
        **{f"holder_{k}_edges_m": a for k, a in zip("xyz", ha, strict=True)},
        sensor_insert_index=np.array(i),
        sensor_holder_index=np.array(j),
        sensor_insert_xyz_m=centers(ia)[i],
        sensor_holder_xyz_m=centers(ha)[j],
        lpm_query_m=q,
        lpm_target=y,
    )
    return q, y


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_tool_holder(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = assembly(r.insert_axes_m, r.holder_axes_m)
    mesh.export(folder)
    q, y = archive_fields(r, folder / "native_fields.npz")
    if not np.allclose(mesh.nodes[mesh.cells].mean(axis=1), q, rtol=0, atol=1e-12):
        raise ValueError("actual solid assembly query mismatch")
    np.savez_compressed(folder / "synthetic_observations.npz", **tool_observations(r))
    meta = {
        "solver": "PINNeAPPle 3-D implicit conjugate insert/holder FV plus local wear",
        "solver_module": "pinneapple_simulation.metallurgy.tool_holder_3d",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "geometry_semantics": "Actual conforming seating contact footprint and 3-D cell geometry; fixed within wear scope.",
        "query_semantics": "Actual insert and holder cell final/peak temperatures. Repeated case-level maximum equivalent patch wear and volume-averaged holder temperature; local native wear map is archived, not a predicted 3-D wear field.",
        "observation_semantics": "Seeded masked observations at fixed nearest physical sensors; force/power from completed previous interval, no future or latent wear inputs. Forward LPM uses geometry and planned conditions only.",
        "observation_seed": 2027,
        "observation_every_steps": 4,
        "observation_missing_probability": 0.08,
        "limitations": r.diagnostics()["limitations"],
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, y


def audit_config(path, c, query, target):
    """Independent raw cell-by-cell backward-Euler balance, contact/wear,
    exact cycle transitions and threshold events. No use of sparse solver API.
    """
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("nonfinite native evidence")
    ia = tuple(a[f"insert_{k}_edges_m"] for k in "xyz")
    ha = tuple(a[f"holder_{k}_edges_m"] for k in "xyz")
    u = np.linspace(0, 1, c.cells + 1)
    v = np.linspace(0, 1, c.holder_cells + 1)
    x = c.thickness_m * (u - c.grading * np.sin(np.pi * u) / np.pi)
    hx = c.thickness_m + c.holder_length_m * (v - c.grading * np.sin(np.pi * v) / np.pi)

    def split(length, n, npch):
        if c.contact_fraction == 1:
            return np.linspace(-length / 2, length / 2, n + 1)
        b = length / 2 - length * np.sqrt(c.contact_fraction)
        return np.concatenate(
            (np.linspace(-length / 2, b, n - npch + 1)[:-1], np.linspace(b, length / 2, npch + 1))
        )

    y = split(c.width_m, c.width_cells, c.patch_width_cells)
    z = split(c.height_m, c.height_cells, c.patch_height_cells)

    def extend(e, r):
        if r == 1:
            return e, 0
        n = c.holder_side_cells
        return np.concatenate(
            (np.linspace(-e[-1] * r, e[0], n + 1)[:-1], e, np.linspace(e[-1], e[-1] * r, n + 1)[1:])
        ), n

    hy, iy = extend(y, c.holder_width_ratio)
    hz, iz = extend(z, c.holder_height_ratio)
    if not all(
        np.allclose(p, q, rtol=0, atol=1e-12)
        for p, q in zip((*ia, *ha), (x, y, z, hx, hy, hz), strict=True)
    ):
        raise ValueError("native insert/holder mesh mismatch")
    di = list(map(np.diff, ia))
    dh = list(map(np.diff, ha))
    si = tuple(map(len, di))
    sh = tuple(map(len, dh))
    vi = di[0][:, None, None] * di[1][None, :, None] * di[2][None, None, :]
    vh = dh[0][:, None, None] * dh[1][None, :, None] * dh[2][None, None, :]
    Ci = c.capacity_j_m3_k * vi
    Ch = c.holder_capacity_j_k * vh / vh.sum()
    t = a["time_s"]
    n = len(t) - 1
    dt = np.diff(t)
    tm = (t[1:] + t[:-1]) / 2
    Ti = a["insert_temperature_k"]
    Th = a["holder_temperature_k"]
    w = a["local_wear_depth_m"]
    if (
        Ti.shape != (n + 1, *si)
        or Th.shape != (n + 1, *sh)
        or w.shape != (n + 1, *si[1:])
        or np.any(dt <= 0)
        or t[0] != 0
        or not np.isclose(t[-1], c.duration_s, atol=1e-8, rtol=0)
        or np.any(np.diff(w, axis=0) < 0)
        or not np.allclose(w[0], 0)
        or w[-1].max() > 0.08 * c.thickness_m
        or not np.allclose(Ti[0], c.ambient_k)
        or not np.allclose(Th[0], c.ambient_k)
    ):
        raise ValueError("native state/time/wear domain mismatch")
    cycle = np.minimum(c.cycles - 1, np.floor(tm / (c.cut_s + c.idle_s)).astype(int))
    endcut = c.cut_s * (1 + c.duty_modulation * np.sin(2 * np.pi * cycle / c.cycles))
    on = (tm - cycle * (c.cut_s + c.idle_s)) < endcut
    for i in range(c.cycles):
        exact = c.cut_s * (1 + c.duty_modulation * np.sin(2 * np.pi * i / c.cycles))
        if not np.isclose(dt[(cycle == i) & on].sum(), exact, rtol=0, atol=1e-8):
            raise ValueError("native variable duty interval mismatch")
    if not np.array_equal(cycle, a["cycle_index"]) or not np.array_equal(on, a["cutting"]):
        raise ValueError("native cutting interval labels mismatch")
    edgey = y[-1] - c.width_m * np.sqrt(c.contact_fraction)
    edgez = z[-1] - c.height_m * np.sqrt(c.contact_fraction)
    wy = np.maximum(0.0, y[1:] - np.maximum(y[:-1], edgey))
    wz = np.maximum(0.0, z[1:] - np.maximum(z[:-1], edgez))
    wy[wy < 1e-12] = 0.0
    wz[wz < 1e-12] = 0.0
    patch = wy[:, None] * wz[None, :]
    A = patch.sum()
    if not np.allclose(patch, a["patch_area_m2"], rtol=1e-10, atol=1e-15) or not np.isclose(
        A, c.contact_area_m2, rtol=1e-10
    ):
        raise ValueError("native spatial patch area invalid")
    mean = (w[:-1] * patch).sum(axis=(1, 2)) / A
    F = np.where(
        on,
        c.cutting_force_n
        * (1 + c.load_modulation * np.cos(2 * np.pi * cycle / c.cycles))
        * (1 + c.wear_force_gain * mean / c.wear_force_scale_m),
        0.0,
    )
    P = F * c.sliding_speed_m_s
    Q = P * c.tool_heat_fraction
    if not all(
        np.allclose(a[k], val, rtol=1e-10, atol=1e-9)
        for k, val in (("step_force_n", F), ("step_cut_power_w", P), ("step_tool_heat_w", Q))
    ):
        raise ValueError("native causal force/heat partition mismatch")
    # Independent backward Euler per-cell reconstruction from actual stored states.
    area = di[1][:, None] * di[2][None, :]
    gh = 2 * c.conductivity_w_m_k * area / di[0][0]
    h = np.where(on, c.cut_face_film_w_m2_k, c.idle_face_film_w_m2_k)[:, None, None] * area
    source = Q[:, None, None] * patch / A
    surf = (gh * Ti[1:, 0] + h * c.ambient_k + source) / (gh + h)
    rate = np.where(
        on[:, None, None] & (patch > 0),
        c.wear_coefficient_ref
        * np.exp(
            c.activation_j_mol / 8.31446261815324 * (1 / c.wear_reference_temperature_k - 1 / surf)
        )
        * c.normal_force_ratio
        * F[:, None, None]
        * c.sliding_speed_m_s
        / (c.hardness_pa * A),
        0.0,
    )
    if not (
        np.allclose(surf, a["step_surface_k"], rtol=1e-10, atol=1e-7)
        and np.allclose(rate, a["step_wear_velocity_m_s"], rtol=1e-9, atol=1e-14)
        and np.allclose(np.diff(w, axis=0), dt[:, None, None] * rate, rtol=1e-8, atol=1e-12)
    ):
        raise ValueError("native surface temperature or local wear recurrence failed")
    contact = area / (
        di[0][-1] / (2 * c.conductivity_w_m_k)
        + c.contact_resistance_k_w * c.area_m2
        + dh[0][0] / (2 * c.holder_k_w_m_k)
    )

    # Compute equal/opposite internal conductive powers using actual face area.
    def conduction(T, d, vol, k):
        power = np.zeros_like(T)
        for axis in range(3):
            left = [slice(None)] * 4
            right = left.copy()
            left[axis + 1] = slice(None, -1)
            right[axis + 1] = slice(1, None)
            il, ir = tuple(left), tuple(right)
            d3 = d[axis].reshape([len(d[axis]) if m == axis else 1 for m in range(3)])
            face = vol / d3
            den = ((d[axis][:-1] + d[axis][1:]) / 2).reshape(
                [len(d[axis]) - 1 if m == axis else 1 for m in range(3)]
            )
            flux = k * face[il[1:]] / den * (T[il] - T[ir])
            power[il] -= flux
            power[ir] += flux
        return power

    err = 0.0
    loss = np.zeros((n, 3))
    loss[:, 0] = (h * (surf - c.ambient_k)).sum(axis=(1, 2))
    contact_hist = []
    ext = (
        dh[1].sum() * dh[2].sum()
        if c.holder_cooling_back_only
        else 2 * (dh[0].sum() * dh[1].sum() + dh[0].sum() * dh[2].sum() + dh[1].sum() * dh[2].sum())
        - c.area_m2
    )
    holder_h = c.holder_cooling_w_k / ext
    for lo in range(0, n, 64):
        hi = min(n, lo + 64)
        ti = Ti[lo + 1 : hi + 1]
        th = Th[lo + 1 : hi + 1]
        pi = conduction(ti, di, vi, c.conductivity_w_m_k)
        ph = conduction(th, dh, vh, c.holder_k_w_m_k)
        pi[:, 0] += source[lo:hi] - h[lo:hi] * (surf[lo:hi] - c.ambient_k)
        qcontact = contact * (
            ti[:, -1] - th[:, 0, iy : iy + c.width_cells, iz : iz + c.height_cells]
        )
        pi[:, -1] -= qcontact
        ph[:, 0, iy : iy + c.width_cells, iz : iz + c.height_cells] += qcontact
        contact_hist.extend(qcontact.sum(axis=(1, 2)))
        for T, power, d, vol, k, film, group in (
            (ti, pi, di, vi, c.conductivity_w_m_k, c.insert_side_film_w_m2_k, 1),
            (th, ph, dh, vh, c.holder_k_w_m_k, holder_h, 2),
        ):
            for axis in range(3):
                for side in (0, -1):
                    if group == 1 and axis == 0:
                        continue
                    if group == 2 and c.holder_cooling_back_only and not (axis == 0 and side == -1):
                        continue
                    loc = [slice(None)] * 3
                    loc[axis] = side
                    loc = tuple(loc)
                    face = vol / d[axis].reshape(
                        [len(d[axis]) if i == axis else 1 for i in range(3)]
                    )
                    af = face[loc].copy()
                    if group == 2 and axis == 0 and side == 0:
                        af[iy : iy + c.width_cells, iz : iz + c.height_cells] = 0.0
                    q = (
                        film
                        * af
                        / (1 + film * d[axis][side] / (2 * k))
                        * (T[(slice(None), *loc)] - c.ambient_k)
                    )
                    power[(slice(None), *loc)] -= q
                    loss[lo:hi, group] += q.sum(axis=(1, 2))
        for T, power, C, old in ((ti, pi, Ci, Ti[lo:hi]), (th, ph, Ch, Th[lo:hi])):
            storage = C * (T - old) / dt[lo:hi, None, None, None]
            err = max(
                err,
                float(np.max(abs(storage - power) / np.maximum(1.0, abs(storage) + abs(power)))),
            )
    if (
        err > 1e-8
        or not np.allclose(contact_hist, a["step_contact_power_w"], rtol=1e-9, atol=1e-6)
        or not np.allclose(loss, a["step_heat_out_w"], rtol=1e-9, atol=1e-6)
    ):
        raise ValueError("independently rebuilt thermal cell/contact/loss balance failed")
    energy = (Ci * Ti).sum(axis=(1, 2, 3)) + (Ch * Th).sum(axis=(1, 2, 3))
    hin = np.r_[0.0, np.cumsum(dt * Q)]
    hout = np.r_[0.0, np.cumsum(dt * loss.sum(axis=1))]
    residual = (energy - energy[0] - hin + hout) / np.maximum(
        1.0, abs(energy[0]) + abs(hin) + abs(hout)
    )
    if not np.allclose(energy, a["total_energy_j"], rtol=1e-10, atol=1e-5):
        raise ValueError("native stored energy mismatch")
    observed = (w >= c.wear_threshold_m).any(axis=0)
    event = np.full(patch.shape, c.duration_s, dtype=float)
    for ij in np.argwhere(observed):
        j, k = ij
        ix = np.flatnonzero(w[:, j, k] >= c.wear_threshold_m)[0]
        event[j, k] = t[ix - 1] + (c.wear_threshold_m - w[ix - 1, j, k]) / rate[ix - 1, j, k]
    if not np.array_equal(observed, a["threshold_observed"]) or not np.allclose(
        event, a["threshold_observation_time_s"], rtol=1e-9, atol=1e-6
    ):
        raise ValueError("native censor/event recurrence mismatch")
    q = np.vstack((centers(ia).reshape(-1, 3), centers(ha).reshape(-1, 3)))
    expected = np.column_stack(
        (
            np.r_[Ti[-1].ravel(), Th[-1].ravel()],
            np.r_[Ti.max(axis=0).ravel(), Th.max(axis=0).ravel()],
            np.full(len(q), w[-1].max()),
            np.full(len(q), np.average(Th[-1], weights=vh)),
        )
    )
    if not (
        np.allclose(a["lpm_query_m"], q, rtol=0, atol=1e-12)
        and np.allclose(a["lpm_target"], expected, rtol=1e-9, atol=1e-7)
        and np.allclose(query, q, rtol=1e-6, atol=1e-8)
        and np.allclose(target, expected, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native target/actual cell coordinates mismatch")
    return float(max(np.max(abs(residual)), err))


def audit_native(path, g, o, query, target):
    return audit_config(path, config_for(g, o), query, target)


def audit_observations(path, sensor_path, g, o):
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        idx = np.arange(1, len(a["time_s"]), 4)
        ia = tuple(a[f"insert_{k}_edges_m"] for k in "xyz")
        ha = tuple(a[f"holder_{k}_edges_m"] for k in "xyz")
        pos = (
            0.15 * c.thickness_m,
            c.width_m * (0.5 - 0.5 * np.sqrt(c.contact_fraction)),
            c.height_m * (0.5 - 0.5 * np.sqrt(c.contact_fraction)),
        )
        hp = (c.thickness_m + 0.25 * c.holder_length_m, 0.0, 0.0)
        i = tuple(
            int(np.argmin(abs((v[:-1] + v[1:]) / 2 - p))) for v, p in zip(ia, pos, strict=True)
        )
        j = tuple(
            int(np.argmin(abs((v[:-1] + v[1:]) / 2 - p))) for v, p in zip(ha, hp, strict=True)
        )
        if not (
            np.array_equal(a["sensor_insert_index"], i)
            and np.array_equal(a["sensor_holder_index"], j)
            and np.allclose(a["sensor_insert_xyz_m"], centers(ia)[i])
            and np.allclose(a["sensor_holder_xyz_m"], centers(ha)[j])
        ):
            raise ValueError("native sensor location mismatch")
        actual = np.column_stack(
            (
                a["insert_temperature_k"][(idx, *i)],
                a["holder_temperature_k"][(idx, *j)],
                a["step_force_n"][idx - 1],
                a["step_cut_power_w"][idx - 1],
            )
        )
        rng = np.random.default_rng(2027)
        values = actual + rng.normal(0.0, [1.5, 1.0, 4.0, 7.0], actual.shape)
        valid = rng.random(actual.shape) >= 0.08
        expected = {
            "channels": np.array(CHANNELS),
            "time_s": a["time_s"][idx],
            "observed": valid,
            "values": np.where(valid, values, 0.0),
            "cutting": a["cutting"][idx - 1],
            "cycle_index": a["cycle_index"][idx - 1],
        }
    with np.load(sensor_path, allow_pickle=False) as d:
        if set(d.files) != set(expected) or not all(
            np.array_equal(d[k], v) for k, v in expected.items()
        ):
            raise ValueError("native synthetic causal sensor replay mismatch")
    return True


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Localized 3D insert-holder thermal and equivalent wear",
        domain="civil machining research",
        fields=FIELDS,
        field_scale=(1000.0, 1000.0, 0.0001, 600.0),
        characteristic_length_m=0.05,
        geometry_params={
            "thickness_m": (0.0055, 0.007),
            "width_m": (0.011, 0.014),
            "height_m": (0.008, 0.011),
            "holder_length_m": (0.020, 0.030),
            "holder_width_ratio": (1.3, 1.7),
            "holder_height_ratio": (1.3, 1.7),
        },
        operating_params={
            "cutting_force_n": (180.0, 250.0),
            "sliding_speed_m_s": (1.4, 1.9),
            "cut_s": (12.0, 17.0),
            "idle_s": (9.0, 13.0),
            "tool_heat_fraction": (0.085, 0.12),
            "contact_resistance_k_w": (0.8, 1.4),
            "contact_fraction": (0.1, 0.2),
            "duty_modulation": (0.05, 0.18),
            "load_modulation": (0.05, 0.15),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle localized implicit 3-D insert/holder FV plus local equivalent wear",
            "implements": "solver",
            "provenance": "Actual insert and holder meshes, contact energy and independent cell-wise replay",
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
