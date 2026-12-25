"""Dimensionless mathematical thin-disc profile campaign."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_disk_radial import (
    DiskConfig,
    audit,
    axes,
    diagnostics,
    solve,
)

CASE_NAME = "academic_disk_radial"
FIELDS = {"flux": "dimensionless", "temperature": "dimensionless"}
ALIASES = ("pde:shakura_sunyaev_accretion_disk",)
LIMITS = {
    "flux_relative_l2": 0.002,
    "temperature_relative_l2": 0.002,
    "source_integral_relative": 0.002,
    "local_balance_relative": 1e-10,
    "total_balance_relative": 1e-10,
    "inner_boundary_relative": 1e-12,
    "thermal_identity_relative": 1e-12,
    "negativity_relative": 1e-12,
    "luminosity_relative": 0.002,
}


def config_for(g, o):
    return DiskConfig(**g, **o)


def geometry(c):
    # Mathematical interval samples for the generic point encoder;
    # interior normals are display embedding only, not physical surfaces.
    r = np.geomspace(1.0, c.outer, 33)
    p = np.column_stack([r, np.zeros(len(r)), np.zeros(len(r))])
    normals = np.tile([0.0, 1.0, 0.0], (len(r), 1))
    normals[0] = [-1.0, 0.0, 0.0]
    normals[-1] = [1.0, 0.0, 0.0]
    return p, normals


def targets(r):
    x = r["radius"]
    return np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))]), np.column_stack(
        [r["flux"], r["temperature"]]
    )


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native radial {key}={d[key]} exceeds {limit}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        nodes_dimensionless=r["radius"],
        segments=np.column_stack([np.arange(c.n), np.arange(1, c.n + 1)]),
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Dimensionless conservative radial midpoint quadrature\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native normalized log-radius FV midpoint quadrature",
                configuration=asdict(c),
                diagnostics=d,
                scope="Canonical normalized SS73 radial flux only for inner_flux=0/source_scale=1; arbitrary synthetic nonnegative boundary lift and scaled source for mathematical shape variation, not calibrated astrophysical regimes. No vertical structure, physical equipment, dynamics, operational design or trajectory.",
                representation="True normalized 1D radial nodes and segments, generic *_m names display only, no physical geometry/CAD.",
                licence="Apache-2.0",
                aliases=ALIASES,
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
            raise ValueError("Native radial archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    r = np.exp(axes(c))
    q2 = np.column_stack([r, np.zeros(len(r)), np.zeros(len(r))])
    if np.asarray(pred).shape != (len(r), 2) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete normalized radial query required")
    return diagnostics(c, np.asarray(pred[:, 0], float), np.asarray(pred[:, 1], float))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic normalized radial thin-disc profile",
        domain="dimensionless astrophysical mathematical source balance",
        fields=FIELDS,
        field_scale=(0.06, 0.5),
        characteristic_length_m=10.0,
        tolerance=0.1,
        geometry_params={"outer": (4.0, 25.0)},
        operating_params={"source_scale": (0.75, 1.25), "inner_flux": (0.0, 0.025)},
        reference={
            "name": "Native log radial conservative midpoint source quadrature",
            "implements": "solver",
            "provenance": "Canonical parameter-free SS73 zero-inner-flux control, synthetic scaled-source and boundary lift extension; independent analytic flux/thermal/luminosity. Nested radial domains group-heldout; not independent physical disks.",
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
    c = DiskConfig()
    cases = {f"canonical_{n}": replace(c, n=n) for n in (8, 16, 32, 64, 128, 256)}
    cases.update(
        {
            "long_domain": replace(c, outer=1e4, n=512),
            "lifted": replace(c, inner_flux=0.025, source_scale=0.8),
            "short_domain": replace(c, outer=2.5),
            "canonical_wide": replace(c, outer=25.0, n=128),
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
    orders = {
        metric: [
            float(np.log2(res[f"canonical_{n}"][metric] / res[f"canonical_{n * 2}"][metric]))
            for n in (8, 16, 32, 64, 128)
        ]
        for metric in ("flux_relative_l2", "temperature_relative_l2", "luminosity_relative")
    }
    d = dict(
        cases=res,
        observed_orders=orders,
        scope="Steady normalized mathematical radial scalar source balance; no time integration. Coarse failures retained. Nested domains no independent physical disks.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
