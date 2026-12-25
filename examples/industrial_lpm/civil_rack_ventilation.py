"""Reduced civil rack-row ventilation transient native solver and LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_rack_ventilation import (
    RackVentilation,
    audit,
    fluxes,
    grid,
    residual,
    solve,
    topology,
    uniform_limit,
    velocities,
)

CASE_NAME = "civil_rack_ventilation"
FIELDS = {
    "u_m_s": "m/s",
    "v_m_s": "m/s",
    "pressure_pa": "Pa",
    "peak_temperature_rise_k": "K",
    "end_temperature_rise_k": "K",
}


def config_for(g, o):
    return RackVentilation(**g, **o)


def geometry(c, r):
    x = r["boundary_points_m"]
    n = r["boundary_normals"]
    # Pressure-supply/return/perimeter and actual blank-panel walls.
    ix = np.linspace(0, len(x) - 1, min(700, len(x)), dtype=int)
    return x[ix], n[ix]


def targets(r):
    t = r["temperature_rise_k"]
    return r["points_m"], np.column_stack(
        (r["velocity_m_s"], r["pressure_pa"], t.max(axis=0), t[-1])
    )


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "mass_relative",
                "global_flow_relative",
                "pressure_law_relative",
                "work_relative",
                "thermal_local_relative",
                "thermal_energy_relative",
                "thermal_step_relative",
                "volume_relative",
            )
        )
        > 1e-8
        or d["temperature_negative_rise"] > 1e-8
    ):
        raise ValueError(f"Reduced ventilation native check failed: {d}")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    native_check(d)
    x, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        region_id=r["region_id"],
        cell_centers_m=r["points_m"],
        cell_size_m=r["cell_size_m"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle nonlinear Darcy–Forchheimer effective ventilation network finite volume and transient sensible heat",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Plan-resolved cold/hot aisles, three porous rack blocks, blank filler walls and end bypass; full 2m height assumed uniform. Illustrative effective anisotropic rack resistance and bulk transport, fixed supply and gauge return; warm-up and cooldown. No turbulent Navier–Stokes, buoyancy, fan curves, 3D stratification, product or room qualification/PUE.",
                "representation": "Full active plan FV cells, face flows, local pressure and transient air thermal histories; model targets both velocity components, gauge pressure and peak/end rises.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-7)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native reduced ventilation dataset mismatch")
        d = audit(c, r)
        native_check(d)
        return d


def predicted_ledger(c, p):
    g = grid(c)
    m = topology(c, g)
    p = np.asarray(p, float)
    if p.shape != (len(g["points_m"]), 5):
        raise ValueError("Expected native full-cell pressure/thermal fields")
    q, _, qo, _ = fluxes(p[:, 2], m)
    r, _ = residual(p[:, 2], m)
    calculated = velocities(g, m, q, qo)
    energy = float(g["volume_m3"] @ p[:, 4] * c.air_density_kg_m3 * c.cp_j_kgk)
    tscale = max(float(np.max(abs(p[:, 3:]))), 1.0)
    return {
        "pressure_mass_reconstructed_relative": float(np.max(abs(r)) / c.supply_m3_s),
        "pressure_return_flow_relative": float(abs(qo.sum() - c.supply_m3_s) / c.supply_m3_s),
        "pressure_negative_relative": float(
            max(0.0, -np.min(p[:, 2])) / max(np.max(abs(p[:, 2])), 1.0)
        ),
        "velocity_pressure_disagreement_relative": float(
            np.linalg.norm(calculated - p[:, :2]) / max(np.linalg.norm(calculated), 1e-12)
        ),
        "negative_temperature_scaled": float(max(0.0, -np.min(p[:, 3:])) / tscale),
        "end_exceeds_peak_scaled": float(max(0.0, np.max(p[:, 4] - p[:, 3])) / tscale),
        "stored_energy_excess_scaled": float(
            max(0.0, energy - c.heat_s * m["source_w"].sum())
            / max(c.heat_s * m["source_w"].sum(), 1.0)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil contained rack row reduced ventilation",
        domain="civil data center bulk ventilation laboratory",
        fields=FIELDS,
        field_scale=(1.5, 1.5, 50.0, 10.0, 10.0),
        characteristic_length_m=3.2,
        tolerance=0.1,
        geometry_params={
            "cold_width_m": (1.0, 1.4),
            "hot_width_m": (0.9, 1.3),
            "rack_depth_m": (0.85, 1.15),
            "rack_pitch_width_m": (0.58, 0.72),
            "bypass_m": (0.07, 0.14),
        },
        operating_params={
            "supply_m3_s": (3.8, 5.2),
            "rack_power_w": (10000.0, 15000.0),
            "rack_alpha_pa_s_m2": (24.0, 36.0),
        },
        reference={
            "name": "Native nonlinear reduced porous ventilation network and conservative transient heat",
            "implements": "solver",
            "provenance": "Civil rack rows and effective resistance network, separate from unresolved full high-Re NS+energy CFD.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = RackVentilation()
    configs = {
        f"space_{lab}": replace(c, resolution=n, heat_steps=160, cool_steps=80)
        for lab, n in (("coarse", 1), ("medium", 2), ("fine", 4))
    }
    configs.update(
        {
            f"time_{lab}": replace(c, heat_steps=n, cool_steps=n // 2)
            for lab, n in (("coarse", 40), ("medium", 80), ("fine", 160), ("reference", 320))
        }
    )
    out = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        out[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    controls = {
        str(n): uniform_limit(replace(c, resolution=n, uniform_control=True, conductivity_w_mk=0.0))
        for n in (1, 2, 4)
    }
    data = {
        "resolutions": out,
        "independent_uniform_1d": controls,
        "space": "Same 3-rack/blank/bypass geometry, 1/2/4 interval subdivisions and .25s time step.",
        "time": "Same topology, 1/.5/.25/.125s timesteps.",
        "control": "Independent uniform nonlinear 1D pressure drop with full-height inlet/return and uniform-load advection-only outlet heat balance; no claim full high-Re CFD.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


def run_transient_refinement(folder):
    """Resolve the power-step transient at nonzero warm-up/cooldown times.

    Late steady peak and near-zero end alone hide transient time-step error.
    Fixed geometry and physical inputs; no surrogate refit or locked selection.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = RackVentilation()
    samples = {}
    results = {}
    for label, dt in (
        ("coarse", 0.125),
        ("medium", 0.0625),
        ("fine", 0.03125),
        ("reference", 0.015625),
    ):
        conf = replace(c, heat_steps=round(c.heat_s / dt), cool_steps=round(c.cool_s / dt))
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        path = folder / label / "native_fields.npz"
        results[label] = audit_native(path, {}, {}, q, y, config=conf)
        with np.load(path, allow_pickle=False) as a:
            samples[label] = {
                str(t): a["temperature_rise_k"][np.argmin(abs(a["time_s"] - t))]
                for t in (1.0, 2.0, 42.0, 44.0)
            }
    ref = samples["reference"]
    peak = max(results["reference"]["temperature_peak_rise_k"], 1.0)
    for label in ("coarse", "medium", "fine"):
        results[label]["sample_relative_l2"] = {
            t: float(np.linalg.norm(a - ref[t]) / max(np.linalg.norm(ref[t]), 1e-12))
            for t, a in samples[label].items()
        }
        results[label]["sample_rmse_over_peak"] = {
            t: float(np.sqrt(np.mean((a - ref[t]) ** 2)) / peak) for t, a in samples[label].items()
        }
    (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
