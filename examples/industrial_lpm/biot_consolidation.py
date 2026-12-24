"""Native layered reservoir Biot consolidation LPM and independent audit."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.biot_consolidation import (
    LIMITATIONS,
    BiotConfig,
    solve_biot,
)

from .continuous_casting import brick_mesh

CASE_NAME = "layered_biot_consolidation"
FIELDS = {
    "pressure_pa": "Pa",
    "vertical_displacement_m": "m",
    "vertical_strain": "1",
    "effective_compression_increment_pa": "Pa",
    "fluid_content_increment": "1",
    "peak_compaction_m": "m",
}


def config_for(g, o):
    return BiotConfig(**g, **o)


def queries(c):
    width = np.sqrt(c.area_m2)
    return np.column_stack(
        (np.full(len(c.dz_m), width / 2), np.full(len(c.dz_m), width / 2), c.centres_m)
    )


def target_for(c, r):
    u = 0.5 * (r.displacement_faces_m[:, 1:] + r.displacement_faces_m[:, :-1])
    return np.column_stack(
        (
            c.initial_pressure_pa + r.pressure_increment_pa[-1],
            u[-1],
            r.strain[-1],
            r.effective_compression_increment_pa[-1],
            r.fluid_content_increment[-1],
            np.max(-u, axis=0),
        )
    )


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    r = solve_biot(c)
    width = np.sqrt(c.area_m2)
    mesh = brick_mesh(([0, width], [0, width], c.edges_m))
    mesh.export(folder)
    q = queries(c)
    y = target_for(c, r)
    np.savez_compressed(folder / "native_fields.npz", **asdict(r), query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle implicit layered linear Biot oedometric FV with exact equilibrium",
                "configuration": asdict(c),
                "diagnostics": r.diagnostics(c),
                "scope": LIMITATIONS,
                "query": "1-D layer-control-volume centres; uniform transverse averages, slab envelope not a 3D field",
                "sign_convention": "Tensile strain/displacement positive, effective compressive stress increment positive, top outflow positive",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, q, y


def audit_native(path, g, o, q, target):
    """Independent coupled constitutive, Darcy/BC and fluid-content reconstruction."""
    c = config_for(g, o)
    M, alpha, S, k = c.material
    dz = c.dz_m
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        pb = a["top_pressure_increment_pa"]
        L = a["applied_load_increment_pa"]
        p = a["pressure_increment_pa"]
        u = a["displacement_faces_m"]
        eps = a["strain"]
        eff = a["effective_compression_increment_pa"]
        fluid = a["fluid_content_increment"]
        flux = a["darcy_flux_faces_m_s"]
        n = len(dz)
        steps = c.steps_per_stage
        if (
            t.shape != (3 * steps + 1,)
            or not np.isfinite(t).all()
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
            or any(v.shape != (len(t), n) or not np.isfinite(v).all() for v in (p, eps, eff, fluid))
            or any(v.shape != (len(t), n + 1) or not np.isfinite(v).all() for v in (u, flux))
            or pb.shape != t.shape
            or L.shape != t.shape
            or not np.allclose(p[0], 0.0)
            or not np.allclose(a["edges_m"], c.edges_m)
            or np.any(c.initial_pressure_pa + p <= 0)
            or np.max(abs(eps)) > 0.02
        ):
            raise ValueError("invalid native Biot states/history")
        expected_t = np.r_[
            np.linspace(0, c.depletion_ramp_s, steps + 1),
            c.depletion_ramp_s + np.linspace(0, c.hold_s, steps + 1)[1:],
            c.depletion_ramp_s + c.hold_s + np.linspace(0, c.recovery_s, steps + 1)[1:],
        ]
        expected_pb = np.r_[
            np.linspace(0, -c.depletion_pa, steps + 1),
            np.full(steps, -c.depletion_pa),
            np.linspace(
                -c.depletion_pa, c.recovery_overpressure_fraction * c.depletion_pa, steps + 1
            )[1:],
        ]
        expected_L = np.r_[
            np.linspace(0, c.load_increment_pa, steps + 1), np.full(2 * steps, c.load_increment_pa)
        ]
        if not (
            np.allclose(t, expected_t)
            and np.allclose(pb, expected_pb)
            and np.allclose(L, expected_L)
        ):
            raise ValueError("native depletion or load schedule mismatch")
        uc = 0.5 * (u[:, 1:] + u[:, :-1])
        rebuilt = np.column_stack(
            (
                c.initial_pressure_pa + p[-1],
                uc[-1],
                eps[-1],
                eff[-1],
                fluid[-1],
                np.max(-uc, axis=0),
            )
        )
        if not np.allclose(q, queries(c), rtol=1e-6, atol=1e-7) or not np.allclose(
            target, rebuilt, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native Biot target reconstruction mismatch")
        stress_scale = max(np.max(abs(L)), np.max(abs(p)), 1.0)
        force = float(
            max(np.max(abs(eff + alpha * p - L[:, None])), np.max(abs(eff + M * eps)))
            / stress_scale
        )
        strain_scale = max(np.max(abs(eps)), 1e-12)
        compatibility = float(
            max(
                np.max(abs(np.diff(u, axis=1) / dz - eps)) / strain_scale,
                np.max(abs(u[:, 0])) / max(c.thickness_m * strain_scale, 1e-12),
            )
        )
        expected_fluid = alpha * eps + S * p
        if not np.allclose(fluid, expected_fluid, atol=1e-12, rtol=1e-10):
            raise ValueError("Biot constitutive fluid content mismatch")
        # Independent face series resistance, including directly prescribed
        # pressure at the top and sealed bottom.
        R = c.fluid_viscosity_pa_s * (dz[:-1] / (2 * k[:-1]) + dz[1:] / (2 * k[1:]))
        qt = 2 * k[-1] / (c.fluid_viscosity_pa_s * dz[-1]) * (p[:, -1] - pb)
        expect_flux = np.column_stack((np.zeros(len(t)), (p[:, :-1] - p[:, 1:]) / R, qt))
        flux_scale = max(float(np.max(abs(expect_flux))), 1e-20)
        darcy = float(np.max(abs(flux - expect_flux)) / flux_scale)
        dt = np.diff(t)
        local = np.diff(expected_fluid, axis=0) * dz + dt[:, None] * np.diff(
            expect_flux[1:], axis=1
        )
        local_scale = max(np.max(abs(expected_fluid * dz)), 1e-12)
        step = float(np.max(abs(local)) / local_scale)
        inventory = c.area_m2 * np.sum(expected_fluid * dz, axis=1)
        drained = c.area_m2 * np.r_[0.0, np.cumsum(dt * qt[1:])]
        scale = max(np.max(abs(inventory - inventory[0])), np.max(abs(drained)), 1.0)
        closure = float(np.max(abs(inventory - inventory[0] + drained)) / scale)
        if not np.allclose(
            a["fluid_inventory_increment_m3"], inventory, rtol=1e-10, atol=1e-8
        ) or not np.allclose(a["cumulative_top_outflow_m3"], drained, rtol=1e-10, atol=1e-8):
            raise ValueError("native Biot cumulative fluid ledger mismatch")
        return force, compatibility, darcy, max(step, closure)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Layered oedometric Biot reservoir consolidation",
        domain="civil reservoir geomechanics",
        fields=FIELDS,
        field_scale=(1e7, 0.08, 0.002, 3e6, 0.002, 0.08),
        characteristic_length_m=50.0,
        geometry_params={
            "thickness_m": (40.0, 60.0),
            "area_m2": (300.0, 500.0),
            "lower_fraction": (0.40, 0.65),
            "lower_modulus_pa": (2e9, 3e9),
            "upper_modulus_pa": (1.5e9, 2.2e9),
            "lower_permeability_m2": (5e-16, 9e-16),
            "upper_permeability_m2": (1.2e-15, 2e-15),
        },
        operating_params={
            "initial_pressure_pa": (11e6, 13e6),
            "depletion_pa": (2e6, 4e6),
            "load_increment_pa": (0.4e6, 1e6),
            "hold_s": (15 * 86400.0, 28 * 86400.0),
            "recovery_overpressure_fraction": (0.10, 0.30),
        },
        tolerance=0.18,
        reference={
            "name": "Native conservative coupled linear Biot FV",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=m.points, normals=m.normals, query=q, target=t)

    return p, simulate
