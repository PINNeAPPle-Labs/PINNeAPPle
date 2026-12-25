"""Independent abstract bounded annulus Laplace campaign; no operational alias."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_annular_harmonic import (
    AnnulusConfig,
    audit,
    axes,
    diagnostics,
    solve,
)

CASE_NAME = "academic_annular_harmonic"
FIELDS = {"scalar": "dimensionless"}
LIMITS = {
    "analytic_relative_l2": 0.01,
    "local_flux_relative": 1e-10,
    "global_flux_relative": 1e-10,
    "mean_flux_relative": 1e-10,
    "energy_identity_relative": 1e-10,
    "bounds_error": 1e-12,
}


def config_for(g, o):
    return AnnulusConfig(**g, **o)


def geometry(c):
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    p = np.column_stack([np.cos(t), np.sin(t), np.zeros(len(t))])
    return np.vstack([c.inner * p, c.inner * c.ratio * p]), np.vstack([-p, p])


def targets(c, r):
    s, t = r["s_edges"], r["theta_edges"]
    rr, th = np.meshgrid(
        c.inner * np.exp((s[:-1] + s[1:]) / 2), (t[:-1] + t[1:]) / 2, indexing="ij"
    )
    return np.column_stack(
        [rr.ravel() * np.cos(th.ravel()), rr.ravel() * np.sin(th.ravel()), np.zeros(rr.size)]
    ), r["scalar"].reshape(-1, 1)


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native annular {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(c, r)
    s, t = r["s_edges"], r["theta_edges"]
    rr, th = np.meshgrid(c.inner * np.exp(s), t[:-1], indexing="ij")
    nodes = np.column_stack(
        [rr.ravel() * np.cos(th.ravel()), rr.ravel() * np.sin(th.ravel()), np.zeros(rr.size)]
    )
    ids = np.arange(rr.size).reshape(rr.shape)
    quads = np.stack(
        [ids[:-1], ids[1:], np.roll(ids[1:], -1, axis=1), np.roll(ids[:-1], -1, axis=1)], axis=-1
    ).reshape(-1, 4)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        nodes_dimensionless=nodes,
        quads=quads,
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Dimensionless bounded annular scalar FV solve\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="SciPy sparse conservative log-polar strip FV",
                configuration=asdict(c),
                diagnostics=d,
                scope="Pure bounded planar dimensionless Laplace Dirichlet rectangle under log-polar coordinate chart; periodic angular identification, synthetic Fourier traces. No physical potential, exterior domain, motion, forces or trajectory. No operational legacy validation or alias.",
                representation="Dimensionless annulus mesh, generic *_m names for display embedding only; no CAD or physical unit.",
                licence="Apache-2.0",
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
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Annular native archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    s, t = axes(c)
    q2, _ = targets(c, dict(s_edges=s, theta_edges=t, scalar=np.zeros((c.n, 4 * c.n))))
    if np.asarray(pred).shape != (len(q2), 1) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete annular scalar query required")
    return diagnostics(c, np.asarray(pred).reshape(c.n, 4 * c.n))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract bounded planar annular scalar harmonic exercise",
        domain="pure dimensionless scalar Laplace equation",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"inner": (0.65, 1.15), "ratio": (1.5, 2.6)},
        operating_params={
            "amplitude": (0.65, 1.25),
            "outer_wave": (-0.5, 0.6),
            "offset": (-0.3, 0.3),
            "third": (-0.25, 0.25),
        },
        reference={
            "name": "Native abstract annulus FV",
            "implements": "solver",
            "provenance": "Synthetic bounded planar dimensionless geometric exercise; independent separation of variables; no physical potential or operational aliases.",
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
    c = AnnulusConfig()
    cases = {f"harmonic_{n}": replace(c, n=n) for n in (4, 8, 16, 32, 64)}
    cases.update(
        {
            "pure_mean": replace(c, amplitude=0, outer_wave=0, third=0),
            "negative_mean": replace(c, offset=-0.3),
            "different_annulus": replace(c, inner=1.1, ratio=2.6),
            "third_only": replace(c, amplitude=0, outer_wave=0, offset=0),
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
    orders = [
        float(
            np.log2(
                res[f"harmonic_{n}"]["analytic_relative_l2"]
                / res[f"harmonic_{2 * n}"]["analytic_relative_l2"]
            )
        )
        for n in (4, 8, 16, 32)
    ]
    d = dict(
        cases=res,
        observed_orders=orders,
        scope="Pure dimensionless bounded planar scalar mathematical problem; independent analytic separation; no legacy operational verification.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
