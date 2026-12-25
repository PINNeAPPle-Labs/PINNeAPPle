"""Native OpenFOAM rack-room laminar analogue and grouped surrogate."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_rack_room_openfoam import (
    LIMITATIONS,
    RackRoomConfig,
    ledger,
    load_native,
    run_case,
)

CASE_NAME = "civil_rack_room_openfoam"
FIELDS = {
    "u_m_s": "m/s",
    "v_m_s": "m/s",
    "w_m_s": "m/s",
    "pressure_pa": "Pa",
    "temperature_rise_k": "K",
}


def config_for(g, o):
    return RackRoomConfig(**g, **o)


def geometry(r):
    i = r["patch_id"] > 0
    return r["face_centers_m"][i], r["face_normal"][i]


def targets(c, r):
    return r["centers_m"], np.column_stack(
        (r["velocity_m_s"], r["pressure_pa"], r["temperature_k"] - c.supply_temperature_k)
    )


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    run_case(c, folder / "openfoam")
    r = load_native(c, folder / "openfoam")
    d = ledger(c, r)
    if (
        max(
            d[k]
            for k in (
                "local_mass_relative",
                "global_mass_relative",
                "inlet_flow_relative",
                "blocked_wall_flux_relative",
                "local_energy_relative",
                "global_energy_relative",
                "volume_relative",
            )
        )
        > 1e-6
        or d["temperature_excess_k"] > 1e-6
    ):
        raise ValueError("Native conservative mass/heat/geometry check failed")
    p, n = geometry(r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=r["patch_id"][r["patch_id"] > 0],
        boundary_points_m=p,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Actual OpenFOAM v1912 buoyantBoussinesqSimpleFoam laminar beta=0",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Actual native face centers/normals, cell centers, U and kinematic p converted to Pa, supply-relative T; signed phi and finite-volume heat flux independently reconstructed. Full native mesh, dictionaries and solver logs retained.",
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
        reread = load_native(c, Path(path).parent / "openfoam")
        for k in r:
            if not np.array_equal(r[k], reread[k]):
                raise ValueError("Native OpenFOAM archive/replay mismatch: " + k)
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native CFD dataset mismatch")
        return ledger(c, r)


def predicted_ledger(c, predicted):
    if predicted.ndim != 2 or predicted.shape[1] != 5 or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite native-field prediction required")
    # No use of true pressure, temperature or velocity/face phi as inputs.
    # Temperature maximum principle only; a cell-centred collocated
    # surrogate cannot supply actual pressure-corrected native face flux.
    d = c.rack_temperature_k - c.supply_temperature_k
    return {
        "temperature_range_excess_scaled": float(
            max(0, -np.min(predicted[:, 4]), np.max(predicted[:, 4]) - d) / max(d, 1.0)
        )
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil 3D solid-rack laminar thermal analogue (native OpenFOAM)",
        domain="civil data-room laboratory",
        fields=FIELDS,
        field_scale=(0.055, 0.055, 0.055, 0.2, 20.0),
        characteristic_length_m=3.0,
        tolerance=0.1,
        geometry_params={
            "length_m": (2.7, 3.3),
            "width_m": (2.3, 2.8),
            "height_m": (1.6, 2.0),
            "rack_height_fraction": (0.58, 0.72),
            "rack_width_fraction": (0.15, 0.20),
        },
        operating_params={
            "inlet_speed_m_s": (0.045, 0.065),
            "supply_temperature_k": (291.0, 294.0),
            "rack_temperature_k": (310.0, 316.0),
            "viscosity_m2_s": (0.035, 0.045),
            "prandtl": (0.65, 0.78),
        },
        reference={
            "name": "Actual OpenFOAM steady incompressible laminar forced thermal analogue",
            "implements": "solver",
            "provenance": LIMITATIONS,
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
    r = {}
    c = RackRoomConfig()
    for label, n, iterations in (
        ("coarse", 1, 500),
        ("medium", 2, 500),
        ("fine", 3, 800),
        ("iterations", 3, 1600),
        ("uniform", 2, 500),
    ):
        conf = replace(
            c,
            n=n,
            iterations=iterations,
            rack_temperature_k=c.supply_temperature_k
            if label == "uniform"
            else c.rack_temperature_k,
        )
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        r[label]["native_cells"] = len(q)
        if label == "uniform":
            r[label]["analytic_uniform_temperature_max_error_k"] = float(np.max(abs(y[:, 4])))
    gates = {}
    for k in (
        "rack_heat_w",
        "return_heat_w",
        "mean_return_rise_k",
        "peak_temperature_k",
        "peak_speed_m_s",
        "max_pressure_pa",
    ):
        a, b = r["medium"][k], r["fine"][k]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[k] = {"relative_change": rel, "threshold": 0.05, "passed": rel <= 0.05}
    (folder / "results.json").write_text(
        json.dumps(
            {"runs": r, "mesh_sensitivity": gates, "scope": LIMITATIONS}, indent=2, allow_nan=False
        )
        + "\n"
    )
    return r, gates
