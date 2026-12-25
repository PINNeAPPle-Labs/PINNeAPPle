"""Native LPM adapter for the civilian curved viscous bend research reference."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.curved_particle_bend import (
    LIMITATIONS,
    CurvedBendConfig,
    audit,
    solve,
)

CASE_NAME = "civil_curved_particle_bend"
FIELDS = {
    "pressure_loss_pa": "Pa",
    "contact_mass_flux_kg_m2_s": "kg/(m2 s)",
    "impact_power_w_m2": "W/m2",
    "normal_impact_power_w_m2": "W/m2",
}


def config_for(g, o):
    return CurvedBendConfig(**g, **o)


def targets(r):
    return np.column_stack([r[k] for k in FIELDS])


def simulate_native(g, o, folder, *, config=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o) if config is None else config
    r = solve(c)
    d = audit(c, r)
    p = r["wall_points_m"]
    n = r["wall_normals"]
    y = targets(r)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=r["vertices_m"],
        surface_triangles=r["surface_triangles"],
    )
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=p, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Developed curved sector Stokes P1 finite elements and one-way exponential Stokes parcel integration",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "query_semantics": "Initial fixed wall cell centres; flux-weighted point parcel first contact; no wall thickness loss.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, p, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("target", "query_m")}
        expected = targets(r)
        if (
            not np.array_equal(a["query_m"], r["wall_points_m"])
            or not np.array_equal(a["target"], expected)
            or not np.allclose(q, r["wall_points_m"], rtol=1e-6, atol=1e-8)
            or not np.allclose(target, expected, rtol=1e-6, atol=1e-11)
        ):
            raise ValueError("Native bend target/query mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil curved viscous process pipe particle impact",
        domain="industrial viscous liquid solids handling",
        fields=FIELDS,
        field_scale=(100.0, 1e-4, 1e-10, 1e-10),
        characteristic_length_m=0.2,
        tolerance=0.15,
        geometry_params={
            "diameter_m": (0.035, 0.045),
            "radius_ratio": (1.7, 2.3),
            "bend_angle_deg": (75.0, 105.0),
        },
        operating_params={
            "mean_velocity_m_s": (0.02, 0.028),
            "liquid_viscosity_pa_s": (1.0, 1.5),
            "particle_diameter_m": (0.00075, 0.0012),
            "solids_rate_kg_s": (0.7e-6, 1.3e-6),
        },
        reference={
            "name": "Native curvature-aware developed Stokes and dilute gravity parcels",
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
