"""Layered 3-D reservoir LPM and independent local phase/pressure replay."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.layered_history_match import (
    LayeredHistoryConfig,
    observation_values,
    simulate_layered,
)

from .continuous_casting import brick_mesh

CASE_NAME = "reservoir_layered_history_match"
FIELDS = {"overpressure_pa": "Pa", "water_saturation": "fraction"}


def config_for(g, o):
    p = dict(o)
    x = np.log(
        [
            p.pop("base_permeability_scale"),
            p.pop("channel_contrast"),
            p.pop("vertical_permeability_ratio"),
        ]
    )
    return LayeredHistoryConfig(**g, **p), x


def write_native(r, folder):
    c = r.config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = brick_mesh(r.axes_m)
    mesh.export(folder)
    q = mesh.nodes[mesh.cells].mean(axis=1)
    y = np.column_stack(
        ((r.pressure_pa[-1] - c.reference_pressure_pa).ravel(), r.saturation[-1].ravel())
    )
    data = {k: v for k, v in vars(r).items() if k not in {"config", "axes_m"}}
    np.savez_compressed(
        folder / "native_fields.npz",
        **data,
        **{f"{k}_edges_m": v for k, v in zip("xyz", r.axes_m, strict=True)},
        lpm_query_m=q,
        lpm_target=y,
        report_observation_values=observation_values(r),
    )
    meta = {
        "solver": "PINNeAPPle 3-D anisotropic conservative Darcy TPFA and explicit upwind phase transport",
        "solver_module": "pinneapple_simulation.oilfield.layered_history_match",
        "scheme_version": 1,
        "configuration": asdict(c),
        "log_permeability_parameters": r.log_params.tolist(),
        "diagnostics": r.diagnostics(),
        "query_semantics": "Actual 3D cell averages; pressure over producer-volume-weighted gauge.",
        "limitations": r.diagnostics()["limitations"],
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, y


def native_fields(g, o, folder):
    c, x = config_for(g, o)
    return write_native(simulate_layered(c, x, record_steps=True), folder)


def audit_reference(path, c, x, query, target):
    """Independently reconstruct material, volume supports, all pressure and
    local phase updates from raw arrays, integrated water and oil balance.
    """
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("nonfinite native 3D evidence")
    axes = tuple(a[f"{k}_edges_m"] for k in "xyz")
    shape = (c.nx, c.ny, c.nz)
    N = int(np.prod(shape))
    dims = c.dimensions_m
    if not all(
        np.allclose(axis, np.linspace(0, L, n + 1), rtol=0, atol=1e-10)
        for axis, L, n in zip(axes, dims, shape, strict=True)
    ):
        raise ValueError("native 3D mesh mismatch")
    grid = np.meshgrid(*[(np.arange(n) + 0.5) / n for n in shape], indexing="ij")
    X, Y, Z = grid
    channel = np.exp(
        -((Y - 0.5 - 0.1 * np.sin(2 * np.pi * X)) ** 2) / (2 * c.channel_width_fraction**2)
    )
    facies = channel * (0.35 + 0.325 * (1 + np.sin(2 * np.pi * Z + 0.2)))
    base, contrast, vert = np.exp(x)
    known = 1 + 0.15 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y) + 0.1 * np.cos(2 * np.pi * Z)
    perturb = 1 + c.truth_perturbation * np.sin(4 * np.pi * X + 3 * np.pi * Y) * np.cos(
        3 * np.pi * Z
    )
    kh = 1e-12 * base * known * perturb * (1 + (contrast - 1) * facies)
    kz = kh * vert * (1 - 0.75 * np.exp(-((Z - 0.5) ** 2) / 0.02))
    K = np.stack((kh, kh, kz), -1)
    por = c.porosity * (
        1 + 0.12 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y) * np.cos(np.pi * Z)
    )
    if not (
        np.allclose(a["log_params"], x, rtol=0, atol=1e-12)
        and np.allclose(a["permeability_m2"], K, rtol=1e-11, atol=0)
        and np.allclose(a["porosity"], por, rtol=1e-11)
        and np.allclose(a["facies"], facies, rtol=1e-11)
    ):
        raise ValueError("native known heterogeneity/anisotropy mismatch")
    pv = por * np.prod(dims) / N

    def support(bounds):
        w = []
        for n, (lo, hi) in zip(shape, bounds, strict=True):
            cells = np.arange(n + 1) / n
            w.append(np.maximum(0.0, np.minimum(cells[1:], hi) - np.maximum(cells[:-1], lo)))
        volume = np.einsum("i,j,k->ijk", *w)
        return volume / volume.sum()

    wi = support(((0, 0.15), (0.35, 0.65), (0.65, 1)))
    wp = support(((0.85, 1), (0.35, 0.65), (0, 0.40)))
    wu = support(((0.40, 0.60), (0.35, 0.65), (0.65, 0.95)))
    wl = support(((0.40, 0.60), (0.20, 0.50), (0.05, 0.35)))
    st = a["step_time_s"]
    t = a["time_s"]
    dt = np.diff(st)
    n = len(dt)
    S = a["step_saturation"]
    P = a["step_pressure_pa"]
    F = a["step_face_flux_m3_s"]
    Sr = a["saturation"]
    Pr = a["pressure_pa"]
    rates = a["step_rate_m3_s"]
    rr = a["report_rate_m3_s"]
    if (
        Sr.shape != (c.reports + 1, *shape)
        or Pr.shape != Sr.shape
        or S.shape != (n, N)
        or P.shape != S.shape
        or np.any(dt <= 0)
        or st[0] != 0
        or not np.isclose(st[-1], t[-1], atol=1e-6, rtol=0)
        or not np.allclose(t, np.arange(c.reports + 1) * c.report_days * 86400, rtol=0, atol=1e-7)
        or np.min(S) < -1e-10
        or np.max(S) > 1 + 1e-10
        or np.min(Sr) < -1e-10
        or np.max(Sr) > 1 + 1e-10
        or np.min(P) <= 0
        or np.min(Pr) <= 0
        or not np.allclose(S[0], c.initial_water)
        or not np.allclose(Sr[0], c.initial_water)
    ):
        raise ValueError("native time/phase/pressure domain mismatch")
    idx = np.searchsorted(st, t - 1e-6)
    if not np.allclose(st[idx], t, rtol=0, atol=1e-6):
        raise ValueError("report not at accepted transport step")
    schedule = c.rate_schedule
    interval = np.minimum(
        c.reports - 1, np.floor((st[:-1] + st[1:]) / (2 * c.report_days * 86400)).astype(int)
    )
    if not np.allclose(rates, schedule[interval], rtol=0, atol=1e-12) or not np.allclose(
        rr, np.r_[schedule[0], schedule]
    ):
        raise ValueError("changed-control schedule mismatch")
    d = np.asarray(dims) / shape

    def rebuild(S, P, rate, flux):
        lam = S * S / c.water_viscosity_pa_s + (1 - S) ** 2 / c.oil_viscosity_pa_s
        f = (S * S / c.water_viscosity_pa_s) / lam
        net = np.zeros_like(S)
        div = np.zeros_like(S)
        raw = []
        for axis in range(3):
            left_index = [slice(None)] * 4
            right_index = left_index.copy()
            left_index[axis + 1] = slice(None, -1)
            right_index[axis + 1] = slice(1, None)
            il, ir = tuple(left_index), tuple(right_index)
            conductivity = K[..., axis][None, ...] * lam
            trans = 2 * np.prod(d) / d[axis] ** 2 / (1 / conductivity[il] + 1 / conductivity[ir])
            q = trans * (P[il] - P[ir])
            raw.append(q.reshape(len(S), -1))
            div[il] += q
            div[ir] -= q
            qw = q * np.where(q >= 0, f[il], f[ir])
            net[il] -= qw
            net[ir] += qw
        if not np.allclose(np.column_stack(raw), flux, rtol=1e-8, atol=1e-11):
            raise ValueError("independent native directional Darcy flux mismatch")
        if np.max(abs(((P - c.reference_pressure_pa) * wp).sum(axis=(1, 2, 3)))) > 1e-6:
            raise ValueError("native producer-support gauge mismatch")
        pres = float(
            np.max(abs(div - rate[:, None, None, None] * (wi - wp)) / rate[:, None, None, None])
        )
        net += rate[:, None, None, None] * (wi - wp * f)
        water_out = rate * (wp * f).sum(axis=(1, 2, 3))
        return pres, net, water_out, f

    support_res = 0.0
    transport_res = 0.0
    out = []
    # Chunk raw steps; verify stored state recurrence without invoking solver.
    Snext = np.vstack((S[1:], Sr[-1].ravel()))
    for lo in range(0, n, 128):
        hi = min(n, lo + 128)
        s = S[lo:hi].reshape(-1, *shape)
        p = P[lo:hi].reshape(-1, *shape)
        pr, net, wout, _ = rebuild(s, p, rates[lo:hi], F[lo:hi])
        expected = s + dt[lo:hi, None, None, None] * net / pv
        transport_res = max(
            transport_res, float(np.max(abs(expected - Snext[lo:hi].reshape(-1, *shape))))
        )
        support_res = max(support_res, pr)
        out.extend(wout.tolist())
    out = np.asarray(out)
    if transport_res > 1e-9 or not np.allclose(
        out, a["step_water_out_m3_s"], rtol=1e-9, atol=1e-12
    ):
        raise ValueError("native local two-phase transport or production mismatch")
    if not np.allclose(
        np.vstack((S, Sr[-1].ravel()))[idx].reshape(-1, *shape), Sr, rtol=1e-10, atol=1e-10
    ):
        raise ValueError("report saturation not in raw step history")
    pr, _, _, fw = rebuild(Sr, Pr, rr, a["report_face_flux_m3_s"])
    support_res = max(support_res, pr)
    wi_c = np.r_[0.0, np.cumsum(dt * rates)][idx]
    wo_c = np.r_[0.0, np.cumsum(dt * out)][idx]
    oo_c = np.r_[0.0, np.cumsum(dt * (rates - out))][idx]
    for name, val in (("water_in_m3", wi_c), ("water_out_m3", wo_c), ("oil_out_m3", oo_c)):
        if not np.allclose(a[name], val, rtol=1e-10, atol=1e-7):
            raise ValueError("cumulative phase ledger mismatch")
    delta = ((Sr - Sr[0]) * pv).sum(axis=(1, 2, 3))
    scale = np.maximum(pv.sum(), wi_c)
    rw = (delta - wi_c + wo_c) / scale
    ro = (-delta + oo_c) / scale
    p = (Pr - c.reference_pressure_pa) / 1e5
    obs = np.column_stack(
        (
            (p * wi).sum(axis=(1, 2, 3)),
            (p * wu).sum(axis=(1, 2, 3)),
            (p * wl).sum(axis=(1, 2, 3)),
            (fw * wp).sum(axis=(1, 2, 3)),
            (Sr * wu).sum(axis=(1, 2, 3)),
            (Sr * wl).sum(axis=(1, 2, 3)),
        )
    )
    q = np.stack(np.meshgrid(*[(v[:-1] + v[1:]) / 2 for v in axes], indexing="ij"), -1).reshape(
        -1, 3
    )
    y = np.column_stack(((Pr[-1] - c.reference_pressure_pa).ravel(), Sr[-1].ravel()))
    if not (
        np.allclose(a["report_observation_values"], obs, rtol=1e-10, atol=1e-9)
        and np.allclose(a["lpm_query_m"], q, rtol=0, atol=1e-10)
        and np.allclose(a["lpm_target"], y, rtol=1e-10, atol=1e-8)
        and np.allclose(query, q, rtol=1e-6, atol=1e-6)
        and np.allclose(target, y, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native final target or monitor observation mismatch")
    return float(max(abs(rw).max(), abs(ro).max(), support_res, transport_res))


def audit_native(path, g, o, query, target):
    c, x = config_for(g, o)
    return audit_reference(path, c, x, query, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Layered 3D conservative oil/water history-match forward reference",
        domain="civil petroleum reservoir research",
        fields=FIELDS,
        field_scale=(1e7, 1.0),
        characteristic_length_m=400.0,
        geometry_params={
            "length_m": (260.0, 340.0),
            "width_m": (150.0, 210.0),
            "thickness_m": (7.0, 9.0),
        },
        operating_params={
            "rate_m3_s": (0.017, 0.024),
            "base_permeability_scale": (0.7, 2.0),
            "channel_contrast": (1.5, 7.0),
            "vertical_permeability_ratio": (0.015, 0.075),
            "channel_width_fraction": (0.10, 0.17),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle 3D anisotropic heterogeneous conservative TPFA",
            "implements": "solver",
            "provenance": "True 3D cell fields, fixed physical well supports and independent per-step pressure/phase transport replay",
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
