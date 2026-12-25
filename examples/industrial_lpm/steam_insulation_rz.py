"""Native multilayer steam-line thermal reference and optional LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.steam_insulation_rz import (
    LIMITATIONS,
    InsulationConfig,
    analytic_steady,
    audit,
    solve,
)

CASE_NAME = "steam_pipe_insulation_multilayer"
FIELDS = {"temperature_k": "K", "temperature_rise_k": "K", "peak_temperature_k": "K"}


def config_for(g, o):
    return InsulationConfig(**g, **o)


def geometry(c, r):
    re, ze = r["radial_edges_m"], r["axial_edges_m"]
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    z = np.linspace(0, c.length_m, 16)
    pts, norm, faces, groups = [], [], [], []
    for i, rad in enumerate([re[0], re[-1]]):
        Z, TH = np.meshgrid(z, theta, indexing="ij")
        p = np.stack((Z, rad * np.cos(TH), rad * np.sin(TH)), axis=-1)
        n = np.stack((np.zeros_like(Z), np.cos(TH), np.sin(TH)), axis=-1)
        if i == 0:
            n = -n
        off = sum(len(x) for x in pts)
        pts.append(p.reshape(-1, 3))
        norm.append(n.reshape(-1, 3))
        groups.extend([i] * p.reshape(-1, 3).shape[0])
        for j in range(len(z) - 1):
            for k in range(len(theta)):
                a = off + j * len(theta) + k
                b = off + j * len(theta) + (k + 1) % len(theta)
                d = a + len(theta)
                e = b + len(theta)
                faces.extend([(a, b, e), (a, e, d)])
    for i, end in enumerate([ze[0], ze[-1]]):
        rr = np.unique(
            np.r_[re[0], re[2 * c.radial_refinement], re[10 * c.radial_refinement], re[-1]]
        )
        R, TH = np.meshgrid(rr, theta, indexing="ij")
        p = np.stack((np.full_like(R, end), R * np.cos(TH), R * np.sin(TH)), axis=-1)
        n = np.zeros_like(p)
        n[..., 0] = -1 if i == 0 else 1
        off = sum(len(x) for x in pts)
        pts.append(p.reshape(-1, 3))
        norm.append(n.reshape(-1, 3))
        groups.extend([i + 2] * p.reshape(-1, 3).shape[0])
        for j in range(len(rr) - 1):
            for k in range(len(theta)):
                a = off + j * len(theta) + k
                b = off + j * len(theta) + (k + 1) % len(theta)
                d = a + len(theta)
                e = b + len(theta)
                faces.extend([(a, b, e), (a, e, d)])
    return np.concatenate(pts), np.concatenate(norm), np.asarray(faces), np.asarray(groups)


def targets(c, r):
    T = r["temperature_k"]
    z = (r["axial_edges_m"][1:] + r["axial_edges_m"][:-1]) / 2
    rad = (r["radial_edges_m"][1:] + r["radial_edges_m"][:-1]) / 2
    Z, R = np.meshgrid(z, rad, indexing="ij")
    q = np.column_stack((Z.ravel(), R.ravel(), np.zeros(Z.size)))
    # All cells and native final, initial-relative, and maximum temperatures; no labels from a model.
    y = np.column_stack((T[-1].ravel(), (T[-1] - c.initial_k).ravel(), T.max(axis=0).ravel()))
    return q, y


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, tri, grp = geometry(c, r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=tri,
        groups=grp,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle axisymmetric solid FV implicit nonlinear ambient",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("native temperature or query mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil steam line: finite multilayer thermal insulation",
        domain="industrial utility thermal insulation",
        fields=FIELDS,
        field_scale=(450.0, 150.0, 450.0),
        characteristic_length_m=1.5,
        tolerance=0.10,
        geometry_params={
            "length_m": (1.4, 2.8),
            "bore_radius_m": (0.06, 0.11),
            "steel_m": (0.004, 0.008),
            "insulation_m": (0.035, 0.095),
            "jacket_m": (0.0007, 0.0012),
        },
        operating_params={
            "insulation_k_w_mk": (0.037, 0.065),
            "insulation_rho_cp_j_m3k": (80000.0, 140000.0),
            "steam_k": (420.0, 490.0),
            "ambient_k": (275.0, 305.0),
            "initial_k": (305.0, 310.0),
            "inner_h_w_m2k": (600.0, 1200.0),
            "outer_h_w_m2k": (7.0, 22.0),
            "wind_variation": (0.05, 0.35),
            "end_h_w_m2k": (3.0, 14.0),
            "emissivity": (0.06, 0.75),
            "ramp_s": (300.0, 900.0),
        },
        reference={
            "name": "Conservative multilayer axisymmetric FV and independently audited boundary heat",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = InsulationConfig()
    configs = {}
    for nz, nr, label in ((12, 1, "coarse"), (24, 2, "medium"), (48, 4, "fine")):
        configs["steady_" + label] = replace(
            c,
            axial_cells=nz,
            radial_refinement=nr,
            steady=True,
            end_h_w_m2k=0.0,
            emissivity=0.0,
            wind_variation=0.0,
        )
        configs["space_" + label] = replace(c, axial_cells=nz, radial_refinement=nr, steps=240)
    for n in (60, 120, 240):
        configs[f"time_{n}"] = replace(c, steps=n)
    results = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        if conf.steady:
            exact, ts = analytic_steady(conf)
            d.update(
                analytic_heat_w=exact,
                analytic_surface_k=ts,
                analytic_heat_relative_error=abs(d["final_inlet_heat_w"] - exact) / exact,
                analytic_surface_absolute_error_k=abs(d["final_surface_max_k"] - ts),
            )
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
