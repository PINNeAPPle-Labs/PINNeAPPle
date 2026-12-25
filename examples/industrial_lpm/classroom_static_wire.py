"""Civil classroom low-current static straight-wire LPM campaign."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.classroom_static_wire import (
    MU0,
    StaticWireConfig,
    assemble,
    audit,
    exact,
    solve,
)

CASE_NAME = "classroom_static_wire"
FIELDS = {"az_wb_m": "Wb/m"}


def config_for(g, o):
    return StaticWireConfig(**g, **o)


def geometry(c, r):
    p = r["points"][np.r_[r["ring_nodes"][c.core_rings - 1], r["boundary"]]]
    n = p / np.linalg.norm(p, axis=1)[:, None]
    return np.column_stack((p * c.reference_radius_m, np.zeros(len(p)))), np.column_stack(
        (n, np.zeros(len(n)))
    )


def targets(c, r):
    p = r["points"] * c.reference_radius_m
    return np.column_stack((p, np.zeros(len(p)))), r["potential_normalized"][
        :, None
    ] * MU0 * c.current_a


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "weak_relative",
                "gauge_max",
                "global_ampere_reaction_relative",
                "energy_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native static scalar weak balance failed")
    # Independent discretization screens declared before campaign (including direct trace).
    if (
        d["continuous_l2"] > 0.05
        or d["continuous_h1"] > 0.15
        or d["polygon_current_relative"] > 0.025
        or max(d["core_circulation_relative"], d["outer_circulation_relative"]) > 0.15
    ):
        raise ValueError(f"Native static scalar approximation outside classroom screen: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    x, n = geometry(c, r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        mesh_points_m=r["points"] * c.reference_radius_m,
        triangles=r["triangles"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native 2D P1 scalar DC classroom wire Galerkin",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "DC <=0.5 A, translation invariant uniform prescribed current, homogeneous nonmagnetic disk and circular numerical gauge zero. Legacy square and gauge at wire radius unchanged. No RF, pulsation, actuator, power device or design/rating.",
                "representation": "Actual dimensional query (m) and A_z Wb/m. Native normalized coordinates by reference radius; u=A_z/(mu0 I), gradients wrt normalized coordinates. Polygon area/current discrepancy explicit.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-10)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-13)
        ):
            raise ValueError("Native static wire archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    p, tri, core, area, grad, K, f, fix, _ = assemble(c)
    if predicted.shape != (len(p), 1) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite nodal A_z required")
    u = predicted[:, 0] / (MU0 * c.current_a)
    r = K @ u - f
    free = np.setdiff1d(np.arange(len(p)), fix)
    ref = exact(c, p)[0]
    energy = float(u @ K @ u / 2)
    work = float(u @ f / 2)
    return {
        "weak_relative": float(np.linalg.norm(r[free]) / f.sum()),
        "gauge_relative": float(np.max(abs(u[fix])) / ref.max()),
        "negative_relative": float(max(0.0, -u.min()) / ref.max()),
        "weak_energy_relative": abs(energy - work) / max(abs(energy), abs(work), 1e-30),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Low-current DC classroom scalar wire reference",
        domain="academic static magnetostatics",
        fields=FIELDS,
        field_scale=(1e-7,),
        characteristic_length_m=0.04,
        tolerance=0.1,
        geometry_params={"radius_m": (0.0055, 0.0095), "reference_radius_m": (0.027, 0.038)},
        operating_params={"current_a": (0.08, 0.45)},
        reference={
            "name": "Native P1 circular scalar static weak solve and independent Ampere limit",
            "implements": "solver",
            "provenance": "DC laboratory <=0.5 A prescribed uniform source, homogeneous scalar medium; numerical outer reference zero gauge, not original square domain.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = StaticWireConfig()
    results = {}
    for label, n in (("coarse", 1), ("medium", 2), ("fine", 4)):
        conf = replace(c, angular=24 * n, core_rings=3 * n, outer_rings=4 * n)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf, screen=False)
        d = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[label] = d
    data = {
        "resolutions": results,
        "scope": "Separate predeclared spatial refinement; direct approximate edge gradient circulation is independent of assembled exact discrete reaction. Circle/polygon discrepancy explicit.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
