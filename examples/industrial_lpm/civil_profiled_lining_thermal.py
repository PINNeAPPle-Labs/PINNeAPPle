"""Fixed civil refractory shell/slab, actual 3D Q1 transient thermal FE.

Lumped capacity and Robin trace, backward Euler; illustrative two-layer
materials and prescribed bulk films. No CFD, combustion, radiation, wear
or measured plant properties.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from .industrial_geometry import revolve_profile, validate_hex

CASE_NAME = "civil_profiled_lining_thermal"
PLANAR_CASE = "civil_layered_wall_thermal"
FIELDS = {"final_temperature_rise_k": "K", "mean_temperature_rise_k": "K"}
RESOLUTION = dict(sectors=16, radial=12, axial=4, steps=80)
PLANAR_RESOLUTION = dict(sectors=3, radial=24, axial=3, steps=80)
LIMITS = dict(
    global_energy_relative=1e-8,
    step_energy_relative=1e-8,
    weak_residual_relative=1e-8,
    conduction_constant_relative=1e-10,
    temperature_undershoot_k=0.5,
    temperature_overshoot_k=0.5,
)
UVW = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    float,
)
UV = UVW[:4, :2]
GAUSS = (-1 / np.sqrt(3), 1 / np.sqrt(3))


def geometry(g, res, planar=False):
    ns, nr, nz = res["sectors"], res["radial"], res["axial"]
    if (
        not all(type(x) is int for x in (ns, nr, nz))
        or nr < 2
        or nr % 2
        or nz < 1
        or ns < (1 if planar else 8)
    ):
        raise ValueError("invalid material-aligned mesh resolution")
    if planar:
        L, W, H = (g[k] for k in ("thickness_m", "width_m", "height_m"))
        if min(L, W, H) <= 0:
            raise ValueError("positive slab dimensions required")
        x = np.linspace(0, L, nr + 1)
        y = np.linspace(0, W, ns + 1)
        z = np.linspace(0, H, nz + 1)
        pts = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
        ids = np.arange(pts.size // 3).reshape(pts.shape[:-1])
        cells = []
        layers = []
        for k in range(nz):
            for j in range(nr):
                for i in range(ns):
                    cells.append(
                        [
                            ids[j, i, k],
                            ids[j + 1, i, k],
                            ids[j + 1, i + 1, k],
                            ids[j, i + 1, k],
                            ids[j, i, k + 1],
                            ids[j + 1, i, k + 1],
                            ids[j + 1, i + 1, k + 1],
                            ids[j, i + 1, k + 1],
                        ]
                    )
                    layers.append(int(j >= nr // 2))
        m = validate_hex(pts.reshape(-1, 3), np.asarray(cells))
        xx = m.nodes[m.surface_faces, 0]
        tags = np.full(len(xx), "insulated", dtype="U12")
        tags[np.all(np.isclose(xx, 0, atol=1e-12, rtol=0), axis=1)] = "inside"
        tags[np.all(np.isclose(xx, L, atol=1e-12, rtol=0), axis=1)] = "outside"
        return m, tags, np.asarray(layers)
    R, H, t = (g[k] for k in ("hearth_radius_m", "height_m", "lining_thickness_m"))
    if min(R, H, t) <= 0 or min(g["belly_ratio"], g["throat_ratio"]) <= 0:
        raise ValueError("invalid profile")
    levels = H * np.array([0, 0.18, 0.34, 0.45, 0.84, 1])
    radii = R * np.array(
        [1, 1, g["belly_ratio"], g["belly_ratio"], g["throat_ratio"], g["throat_ratio"]]
    )
    z = np.r_[
        np.concatenate(
            [
                np.linspace(a, b, nz, endpoint=False)
                for a, b in zip(levels[:-1], levels[1:], strict=True)
            ]
        ),
        levels[-1],
    ]
    inner = np.interp(z, levels, radii)
    m, tags = revolve_profile(z, inner, inner + t, sectors=ns, radial=nr)
    layers = np.tile(np.repeat(np.arange(nr) >= nr // 2, ns), len(z) - 1).astype(int)
    return m, tags, layers


def shapes(q):
    fac = 1 + UVW * q
    N = np.prod(fac, axis=1) / 8
    grad = np.column_stack(
        [UVW[:, j] * np.prod(fac[:, [k for k in range(3) if k != j]], axis=1) / 8 for j in range(3)]
    )
    return N, grad


def operators(g, o, res, planar=False):
    m, tags, layers = geometry(g, res, planar)
    n = len(m.nodes)
    X = m.nodes[m.cells]
    kval = np.asarray([o["conductivity_hot_w_m_k"], o["conductivity_back_w_m_k"]])[layers]
    cap = np.asarray([o["capacity_hot_j_m3_k"], o["capacity_back_j_m3_k"]])[layers]
    hi, ho = o["hot_film_w_m2_k"], o["cold_film_w_m2_k"]
    if min(kval.min(), cap.min(), hi, ho) <= 0:
        raise ValueError("positive material properties and films required")
    stiffness = np.zeros((len(X), 8, 8))
    mass = np.zeros((len(X), 8))
    vol = np.zeros(len(X))
    for a in GAUSS:
        for b in GAUSS:
            for c in GAUSS:
                N, dN = shapes(np.array([a, b, c]))
                J = X.transpose(0, 2, 1) @ dN
                det = np.linalg.det(J)
                if np.any(det <= 0):
                    raise ValueError("nonpositive native Jacobian")
                B = dN[None, :, :] @ np.linalg.inv(J)
                stiffness += (kval * det)[:, None, None] * (B @ B.transpose(0, 2, 1))
                mass += (cap * det)[:, None] * N
                vol += det
    ids = m.cells
    K = coo_matrix(
        (stiffness.ravel(), (np.repeat(ids, 8, axis=1).ravel(), np.tile(ids, (1, 8)).ravel())),
        shape=(n, n),
    ).tocsr()
    C = np.bincount(ids.ravel(), weights=mass.ravel(), minlength=n)
    areas = []
    for tag in ("inside", "outside"):
        f = m.surface_faces[tags == tag]
        Y = m.nodes[f]
        weights = np.zeros((len(f), 4))
        for a in GAUSS:
            for b in GAUSS:
                fac = 1 + UV * [a, b]
                N = np.prod(fac, axis=1) / 4
                dN = np.column_stack((UV[:, 0] * fac[:, 1], UV[:, 1] * fac[:, 0])) / 4
                J = Y.transpose(0, 2, 1) @ dN
                dA = np.linalg.norm(np.cross(J[:, :, 0], J[:, :, 1]), axis=1)
                if np.any(dA <= 0):
                    raise ValueError("invalid actual facet area")
                weights += dA[:, None] * N
        areas.append(np.bincount(f.ravel(), weights=weights.ravel(), minlength=n))
    if (
        np.any(C <= 0)
        or not all(np.isfinite(v).all() for v in (K.data, C, *areas))
        or min(v.sum() for v in areas) <= 0
    ):
        raise ValueError("invalid assembled thermal operator")
    p = m.nodes
    theta = np.arctan2(p[:, 1], p[:, 0])
    z = p[:, 2] / p[:, 2].max()
    amplitude = o.get("azimuthal_contrast", 0.0)
    if not 0 <= amplitude <= 0.4:
        raise ValueError("contrast outside declared bound")
    shape = (
        np.ones(n)
        if planar
        else 1 - 0.5 * amplitude * (1 - np.cos(theta)) * (0.5 + 0.5 * np.sin(np.pi * z))
    )
    return m, tags, layers, K, C, areas[0], areas[1], shape, vol


def heat_history(o, res, shape):
    n = res["steps"]
    end = o["report_time_s"]
    if (
        type(n) is not int
        or n < 2
        or end <= 0
        or o["ramp_fraction"] <= 0
        or o["hot_bulk_k"] < o["cold_bulk_k"]
    ):
        raise ValueError("invalid thermal history")
    times = np.linspace(0, end, n + 1)
    hot = (o["hot_bulk_k"] - o["cold_bulk_k"]) * (1 - np.exp(-times / (o["ramp_fraction"] * end)))
    return times, hot[:, None] * shape


def resolution(res, planar):
    return (PLANAR_RESOLUTION if planar else RESOLUTION) if res is None else res


def solve(g, o, res=None, planar=False):
    res = resolution(res, planar)
    m, tags, layers, K, C, ai, ao, shape, vol = operators(g, o, res, planar)
    time, bulk = heat_history(o, res, shape)
    dt = time[1] - time[0]
    hi = o["hot_film_w_m2_k"] * ai
    ho = o["cold_film_w_m2_k"] * ao
    lu = splu((K + diags(C / dt + hi + ho)).tocsc())
    T = np.zeros((len(time), len(C)))
    for n in range(1, len(time)):
        T[n] = lu.solve(C / dt * T[n - 1] + hi * bulk[n])
    if not np.isfinite(T).all():
        raise ValueError("nonfinite native heat history")
    return m, tags, layers, T, time, bulk, vol


def ledger(g, o, res, T, time, planar=False):
    m, tags, layers, K, C, ai, ao, shape, vol = operators(g, o, res, planar)
    tx, bulk = heat_history(o, res, shape)
    if (
        T.shape != (len(tx), len(C))
        or time.shape != tx.shape
        or not np.array_equal(time, tx)
        or not np.isfinite(T).all()
        or np.any(T[0] != 0)
    ):
        raise ValueError("native thermal history/time/initial mismatch")
    hi = o["hot_film_w_m2_k"] * ai
    ho = o["cold_film_w_m2_k"] * ao
    dT = T[1:] - T[:-1]
    dt = np.diff(time)
    fhi = (bulk[1:] - T[1:]) @ hi
    fho = T[1:] @ ho
    stored = dT @ C
    net = (fhi - fho) * dt
    scale = max(np.max(abs(stored)), np.max(abs(net)), 1.0)
    global_scale = max(abs(stored.sum()), np.sum(abs(net)), 1.0)
    r = dT * C[None, :] / dt[:, None] + (K @ T[1:].T).T + (hi + ho) * T[1:] - bulk[1:] * hi
    qscale = max(np.max(abs(bulk[1:] * hi)), 1.0)
    diag = dict(
        global_energy_relative=float(abs(stored.sum() - net.sum()) / global_scale),
        step_energy_relative=float(np.max(abs(stored - net)) / scale),
        weak_residual_relative=float(np.max(abs(r)) / qscale),
        conduction_constant_relative=float(
            np.max(abs(K @ np.ones(len(C)))) / max(np.max(abs(K.data)), 1.0)
        ),
        temperature_undershoot_k=float(max(0.0, -T.min())),
        temperature_overshoot_k=float(max(0.0, T.max() - (o["hot_bulk_k"] - o["cold_bulk_k"]))),
        stored_heat_j=float(stored.sum()),
        hot_heat_j=float(fhi @ dt),
        cold_heat_j=float(fho @ dt),
        max_final_rise_k=float(T[-1].max()),
        capacity_weighted_mean_final_k=float(T[-1] @ C / C.sum()),
        n_cells=len(m.cells),
        n_nodes=len(C),
        true_integrated_volume_m3=float(vol.sum()),
        hot_area_m2=float(ai.sum()),
        cold_area_m2=float(ao.sum()),
    )
    return diag, np.column_stack((fhi, fho, stored, net))


def independent_steady(g, o, res, planar=False):
    """Independent 1D layered series resistance, straight cylinder or slab."""
    m, _, _, K, C, ai, ao, shape, _ = operators(g, o, res, planar)
    hi = o["hot_film_w_m2_k"]
    ho = o["cold_film_w_m2_k"]
    kh = o["conductivity_hot_w_m_k"]
    kb = o["conductivity_back_w_m_k"]
    delta = o["hot_bulk_k"] - o["cold_bulk_k"]
    T = splu((K + diags(hi * ai + ho * ao)).tocsc()).solve(hi * ai * delta)
    if planar:
        L = g["thickness_m"]
        x = m.nodes[:, 0]
        flux = delta / (1 / hi + 0.5 * L / kh + 0.5 * L / kb + 1 / ho)
        exact = (
            delta - flux / hi - flux * (np.minimum(x, L / 2) / kh + np.maximum(x - L / 2, 0) / kb)
        )
        heat = flux * g["width_m"] * g["height_m"]
    else:
        if g["belly_ratio"] != 1 or g["throat_ratio"] != 1:
            raise ValueError("analytic control requires straight cylinder")
        ri = g["hearth_radius_m"]
        rm = ri + g["lining_thickness_m"] / 2
        ro = ri + g["lining_thickness_m"]
        r = np.linalg.norm(m.nodes[:, :2], axis=1)
        flux = delta / (1 / (hi * ri) + np.log(rm / ri) / kh + np.log(ro / rm) / kb + 1 / (ho * ro))
        exact = (
            delta
            - flux / (hi * ri)
            - flux * (np.log(np.minimum(r, rm) / ri) / kh + np.maximum(np.log(r / rm), 0) / kb)
        )
        heat = flux * 2 * np.pi * g["height_m"]
    measured = float(T @ ao * ho)
    return dict(
        relative_temperature_l2=float(
            np.linalg.norm(T - exact) / max(np.linalg.norm(exact), 1e-12)
        ),
        relative_heat_error=float(abs(measured - heat) / max(abs(heat), 1e-12)),
        native_heat_w=measured,
        analytic_heat_w=float(heat),
        n_cells=len(m.cells),
    )


def audit_native(path, g, o, query=None, target=None, res=None, planar=False):
    res = resolution(res, planar)
    m, tags, layers = geometry(g, res, planar)
    with np.load(path, allow_pickle=False) as f:
        T = f["temperature_rise_history_k"]
        time = f["time_s"]
        q = f["query_m"]
        v = f["target"]
        flux = f["boundary_energy_ledger"]
        mat = f["cell_layer"]
        cells = f["cells"]
        archived_bulk = f["bulk_rise_k"]
        archived_tags = f["face_tags"]
        vol = f["cell_volume_m3"]
    diag, ref = ledger(g, o, res, T, time, planar)
    _, _, _, _, _, _, _, shape, expected_vol = operators(g, o, res, planar)
    _, expected_bulk = heat_history(o, res, shape)
    if (
        not np.array_equal(cells, m.cells)
        or not np.array_equal(mat, layers)
        or not np.array_equal(q, m.nodes)
        or not np.array_equal(archived_tags, tags)
        or not np.array_equal(archived_bulk, expected_bulk)
        or not np.array_equal(vol, expected_vol)
        or not np.allclose(v, np.column_stack((T[-1], T[1:].mean(0))), rtol=1e-12, atol=1e-10)
        or not np.allclose(flux, ref, rtol=1e-10, atol=1e-7)
    ):
        raise ValueError("native thermal geometry, ledger or target mismatch")
    if query is not None and (
        not np.allclose(query, q, rtol=2e-6, atol=1e-7)
        or not np.allclose(target, v, rtol=2e-6, atol=1e-5)
    ):
        raise ValueError("native thermal dataset mismatch")
    return diag


def native(g, o, folder, res=None, planar=False):
    res = resolution(res, planar)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    m, tags, layers, T, time, bulk, vol = solve(g, o, res, planar)
    diag, flux = ledger(g, o, res, T, time, planar)
    v = np.column_stack((T[-1], T[1:].mean(0)))
    m.export(folder)
    np.savez_compressed(
        folder / "native_fields.npz",
        query_m=m.nodes,
        cells=m.cells,
        cell_layer=layers,
        temperature_rise_history_k=T,
        time_s=time,
        target=v,
        boundary_energy_ledger=flux,
        face_tags=tags,
        bulk_rise_k=bulk,
        cell_volume_m3=vol,
    )
    failed = {k: diag[k] for k, vv in LIMITS.items() if diag[k] > vv}
    rec = dict(
        solver="PINNeAPPle SciPy sparse Q1 conduction; lumped capacity and Robin trace; backward Euler",
        geometry=g,
        operating=o,
        resolution=res,
        planar=planar,
        metrics=diag,
        thresholds=LIMITS,
        failed=failed,
        production_approved=False,
        limitations="Fixed illustrative layered solid conduction; prescribed films/bulk heat only; no CFD, reactions, radiation, wear or experimental calibration.",
    )
    (folder / "provenance.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    if failed:
        raise ValueError(f"native civil lining admission {failed}")
    return m, m.nodes, v, diag


def predicted_ledger(g, o, pred, res=None, planar=False):
    res = resolution(res, planar)
    m, _, _, K, C, ai, ao, shape, _ = operators(g, o, res, planar)
    time, bulk = heat_history(o, res, shape)
    if pred.shape != (len(C), 2) or not np.isfinite(pred).all():
        raise ValueError("native nodal prediction shape")
    final, avg = pred.T
    hi = o["hot_film_w_m2_k"] * ai
    ho = o["cold_film_w_m2_k"] * ao
    end = time[-1]
    Qh = end * (hi @ (bulk[1:].mean(0) - avg))
    Qc = end * (ho @ avg)
    stored = C @ final
    return dict(
        energy_relative=float(abs(stored - Qh + Qc) / max(abs(stored), abs(Qh) + abs(Qc), 1.0)),
        negative_rise_k=float(max(0.0, -pred.min())),
        upper_excess_k=float(max(0.0, pred.max() - (o["hot_bulk_k"] - o["cold_bulk_k"]))),
    )


def make(case_name, native_dir):
    import pinneapple as pp

    planar = case_name == PLANAR_CASE
    if case_name not in (CASE_NAME, PLANAR_CASE):
        raise ValueError(case_name)
    g = (
        {"thickness_m": (0.18, 0.32), "width_m": (0.4, 0.6), "height_m": (0.6, 0.8)}
        if planar
        else {
            "hearth_radius_m": (2.7, 3.4),
            "height_m": (14.0, 18.0),
            "lining_thickness_m": (0.38, 0.52),
            "belly_ratio": (1.18, 1.32),
            "throat_ratio": (0.65, 0.8),
        }
    )
    o = {
        "conductivity_hot_w_m_k": (1.5, 2.5),
        "conductivity_back_w_m_k": (0.3, 0.7),
        "capacity_hot_j_m3_k": (1.6e6, 2.4e6),
        "capacity_back_j_m3_k": (0.5e6, 1.1e6),
        "hot_bulk_k": (750.0, 950.0),
        "cold_bulk_k": (295.0, 320.0),
        "hot_film_w_m2_k": (30.0, 60.0),
        "cold_film_w_m2_k": (8.0, 20.0),
        "report_time_s": (2400.0, 7200.0),
        "ramp_fraction": (0.1, 0.25),
    }
    if not planar:
        o["azimuthal_contrast"] = (0.05, 0.25)
    problem = pp.lpm.problem(
        case_name,
        dim=3,
        title=case_name.replace("_", " "),
        domain="civil thermal engineering",
        fields=FIELDS,
        field_scale=(500.0, 500.0),
        characteristic_length_m=1.0 if planar else 16.0,
        geometry_params=g,
        operating_params=o,
        tolerance=0.2,
        reference={
            "name": "Native sparse Q1 thermal conduction",
            "implements": "solver",
            "provenance": "Actual geometry, 3D FE transient temperature, capacity and film ledger; illustrative prescribed heat",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, t, _ = native(
            spec.geometry, spec.operating, Path(native_dir) / spec.label, planar=planar
        )
        return pp.lpm.case(spec, points=m.points, normals=m.normals, query=q, target=t)

    return problem, simulate
