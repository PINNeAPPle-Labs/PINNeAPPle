"""CPU finite solid assembly and cooldown LPM with native field evidence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.cpu_package_cooldown import (
    CPUCooldown,
    assemble,
    audit,
    grid,
    slab_limit,
    solve,
)

CASE_NAME = "cpu_package_cooldown"
FIELDS = {"peak_temperature_rise_k": "K", "final_temperature_rise_k": "K"}


def config_for(g, o):
    return CPUCooldown(**g, **o)


def geometry(c, r):
    # Native actual exterior FV faces of solid union, deterministic context subset.
    x, n = r["boundary_points_m"], r["boundary_normals"]
    ix = np.linspace(0, len(x) - 1, min(700, len(x)), dtype=int)
    return x[ix], n[ix]


def targets(r):
    t = r["temperature_rise_k"]
    q = r["points_m"]
    return q, np.column_stack((t.max(axis=0), t[-1]))


def check_native(c, d):
    if (
        max(
            d[k]
            for k in (
                "local_residual_relative",
                "energy_residual_relative",
                "energy_step_relative",
                "volume_relative",
            )
        )
        > 1e-8
        or d["negative_rise_k"] > 1e-8
    ):
        raise ValueError(f"Native CPU thermal verification failed: {d}")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    check_native(c, d)
    x, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        exterior_face_centers_m=r["boundary_points_m"],
        exterior_face_normals=r["boundary_normals"],
        material_id=r["material_id"],
        cell_centers_m=r["points_m"],
        cell_size_m=r["cell_size_m"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle conforming heterogeneous solid FV backward Euler",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Finite silicon die, two TIMs, copper spreader, aluminum base and extruded fins, uniform die volumetric power step and cooldown, interface contact resistance, prescribed exterior Robin film. No resolved air, fan or commercial CPU calibration; no safety rating.",
                "representation": "Every native solid cell and every timestep, all targets peak/end rise. Exterior context sampled from actual face centers (max 700).",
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
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native CPU dataset mismatch")
        d = audit(c, r)
        check_native(c, d)
        return d


def predicted_ledger(c, predicted):
    m = assemble(c, grid(c))
    p = np.asarray(predicted, float)
    if p.shape != (len(m["capacity_j_k"]), 2):
        raise ValueError("Expected complete native solid query targets")
    scale = max(float(np.max(abs(p))), 1.0)
    capacity = m["capacity_j_k"]
    input_j = c.power_w * c.heat_s
    final = float(capacity @ p[:, 1])
    return {
        "negative_rise_scaled": float(max(0.0, -np.min(p)) / scale),
        "end_exceeds_peak_scaled": float(max(0.0, np.max(p[:, 1] - p[:, 0])) / scale),
        "final_excess_energy_scaled": float(max(0.0, final - input_j) / max(input_j, 1.0)),
        "final_negative_energy_scaled": float(max(0.0, -final) / max(input_j, 1.0)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Finite CPU package and cooling fin transient",
        domain="civil electronics thermal laboratory",
        fields=FIELDS,
        field_scale=(30.0, 20.0),
        characteristic_length_m=0.064,
        tolerance=0.1,
        geometry_params={
            "width_m": (0.058, 0.070),
            "length_m": (0.058, 0.070),
            "die_m": (0.012, 0.016),
            "spreader_m": (0.030, 0.034),
            "fin_height_m": (0.024, 0.034),
            "tim_upper_m": (0.00010, 0.00022),
        },
        operating_params={
            "power_w": (30.0, 48.0),
            "film_fin_w_m2k": (34.0, 56.0),
            "contact_m2k_w": (1e-5, 3e-5),
        },
        reference={
            "name": "Native 3D conservative coupled solid FV; independent planar multilayer thermal control",
            "implements": "solver",
            "provenance": "Illustrative solid materials, prescribed ambient film and contact resistance; no CFD or product qualification.",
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
    c = CPUCooldown()
    variants = {
        f"space_{lab}": replace(c, refinement=n, heat_steps=120, cool_steps=180)
        for lab, n in (("coarse", 1), ("medium", 2), ("fine", 3))
    }
    variants.update(
        {
            f"time_{lab}": replace(c, heat_steps=n, cool_steps=n * 3 // 2)
            for lab, n in (("coarse", 30), ("medium", 60), ("fine", 120), ("reference", 240))
        }
    )
    out = {}
    for name, conf in variants.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf)
        out[name] = audit_native(folder / name / "native_fields.npz", {}, {}, q, y, config=conf)
    slab = {str(n): slab_limit(replace(c, slab_control=True, refinement=n)) for n in (1, 2, 3)}
    # Insulated case provides independently known total stored energy at every step.
    ins = replace(c, film_fin_w_m2k=0.0, film_package_w_m2k=0.0)
    _, _, q, y = simulate_native({}, {}, folder / "insulated", config=ins)
    out["insulated"] = audit_native(
        folder / "insulated/native_fields.npz", {}, {}, q, y, config=ins
    )
    with np.load(folder / "insulated/native_fields.npz", allow_pickle=False) as r:
        expected = np.r_[0, np.cumsum(r["power_w"] * np.diff(r["time_s"]))]
        out["insulated"]["exact_energy_relative"] = float(
            np.max(abs(r["temperature_rise_k"] @ r["capacity_j_k"] - expected))
            / max(expected.max(), 1.0)
        )
    result = {
        "resolutions": out,
        "slab_planar_exact": slab,
        "space": "Fixed dt .5s, conforming each plane interval subdivided 1/2/3. Compare peak/final die and ambient energy, not a universal mesh convergence claim.",
        "time": "Fixed grid refinement1, 2/1/.5/.25s maximum step.",
        "control": "Independent steady planar exact series resistance plus quadratic silicon volume source; insulated integrated input energy at every archived time.",
    }
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
