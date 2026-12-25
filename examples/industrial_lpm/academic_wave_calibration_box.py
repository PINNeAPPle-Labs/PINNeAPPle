"""Pure normalized bounded 3D scalar mathematical calibration box campaign."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_wave_calibration_box import (
    WaveBoxConfig,
    audit,
    axes,
    diagnostics,
    solve,
)

CASE_NAME = "academic_wave_calibration_box"
FIELDS = {"scalar_final": "dimensionless", "velocity_half": "dimensionless"}
ALIASES = ("pde:wave_ultrasound_3d",)
LIMITS = {
    "continuum_relative_l2": 0.08,
    "semidiscrete_relative_l2": 0.03,
    "energy_relative": 1e-10,
    "boundary_relative": 1e-12,
    "native_energy_drift": 1e-10,
    "step_residual_relative": 1e-10,
}


def config_for(g, o):
    return WaveBoxConfig(**g, **o)


def geometry(c):
    e = axes(c)
    p = []
    normals = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        a, b = np.meshgrid(
            (e[other[0]][1:] + e[other[0]][:-1]) / 2,
            (e[other[1]][1:] + e[other[1]][:-1]) / 2,
            indexing="ij",
        )
        for sign in (-1, 1):
            q = np.zeros((a.size, 3))
            q[:, other[0]] = a.ravel()
            q[:, other[1]] = b.ravel()
            q[:, axis] = e[axis][0 if sign < 0 else -1]
            n = np.zeros_like(q)
            n[:, axis] = sign
            p.append(q)
            normals.append(n)
    return np.concatenate(p), np.concatenate(normals)


def targets(r):
    x, y, z = np.meshgrid(r["x"], r["y"], r["z"], indexing="ij")
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()]), np.column_stack(
        [r["history"][-1].ravel(), r["velocity_half"].ravel()]
    )


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native mathematical scalar wave {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    ids = np.arange(len(q)).reshape((c.n + 1,) * 3)
    cells = np.argwhere(np.ones((c.n,) * 3, bool))
    hexa = np.column_stack(
        [
            ids[tuple((cells + v).T)]
            for v in (
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            )
        ]
    )
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        nodes_dimensionless=q,
        hexahedra=hexa,
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native bounded mathematical node-centred scalar wave leapfrog\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native 3D centered finite differences, second-order leapfrog, exact homogeneous Dirichlet nodes",
                configuration=asdict(c),
                diagnostics=d,
                scope="Pure low-amplitude normalized bounded mathematical calibration box, synthetic separated initial modes, no source, exact zero Dirichlet, explicit initial scalar and derivative. No real hardware/material, source arrays, detection, medical treatment, sonar, blast, audio or operational application. No physical CAD; actual dimensionless grid and hexahedra.",
                licence="Apache-2.0",
                aliases=ALIASES,
                query_semantics="Final scalar and staggered half-step velocity (finite difference in normalized time), not learned trajectory. Generic *_m names display only.",
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native mathematical wave archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    e = axes(c)
    x, y, z = np.meshgrid(*e, indexing="ij")
    q2 = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    if np.asarray(pred).shape != (len(q2), 2) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete mathematical wave box query required")
    p = np.asarray(pred, float)
    return diagnostics(c, p[:, 0].reshape(x.shape), p[:, 1].reshape(x.shape))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract 3D bounded scalar wave mathematical calibration box",
        domain="pure normalized 3D scalar wave equation",
        fields=FIELDS,
        field_scale=(0.1, 0.6),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"Lx": (0.85, 1.2), "Ly": (0.8, 1.15), "Lz": (0.85, 1.25)},
        operating_params={
            "c": (0.85, 1.15),
            "amplitude": (0.05, 0.1),
            "secondary": (-0.025, 0.025),
            "initial_velocity": (-0.06, 0.06),
            "duration": (0.25, 0.5),
        },
        reference={
            "name": "Native 3D centered finite differences and independent exact scalar modes",
            "implements": "solver",
            "provenance": "Pure normalized mathematical wave, low amplitude synthetic modes, no hardware or operational use.",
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
    c = WaveBoxConfig()
    cases = {f"space_{n}": replace(c, n=n, cfl=0.2) for n in (4, 8, 12, 16, 24)}
    cases.update({f"time_{a}": replace(c, n=12, cfl=a) for a in (0.6, 0.3, 0.15, 0.075)})
    cases.update(
        {
            "zero": replace(c, amplitude=0, secondary=0, initial_velocity=0),
            "velocity_only": replace(c, amplitude=0, secondary=0),
            "rectangular": replace(c, Lx=1.3, Ly=0.8, Lz=1.2),
            "single_mode": replace(c, secondary=0, initial_velocity=0),
        }
    )
    res = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as e:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(e)
        res[name] = d
    space = [
        float(
            np.log(
                res[f"space_{a}"]["space_only_relative_l2"]
                / res[f"space_{b}"]["space_only_relative_l2"]
            )
            / np.log(b / a)
        )
        for a, b in ((4, 8), (8, 12), (12, 16), (16, 24))
    ]
    time = [
        float(
            np.log(
                res[f"time_{a}"]["semidiscrete_relative_l2"]
                / res[f"time_{b}"]["semidiscrete_relative_l2"]
            )
            / np.log(res[f"time_{a}"]["dt"] / res[f"time_{b}"]["dt"])
        )
        for a, b in ((0.6, 0.3), (0.3, 0.15), (0.15, 0.075))
    ]
    d = dict(
        cases=res,
        space_orders=space,
        time_orders=time,
        scope="Pure dimensionless scalar math, independent exact continuum/semidiscrete mode solutions, full native histories and discrete half-step invariant. Coarse failures preserved; no physical field validation.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
