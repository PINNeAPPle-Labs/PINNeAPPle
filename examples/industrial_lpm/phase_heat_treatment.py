"""Half-slab binary heat treatment LPM adapter and independent native ledger."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.phase_heat_treatment import (
    LIMITATIONS,
    HeatTreatmentConfig,
    solve_heat_treatment,
)

from .continuous_casting import brick_mesh

CASE_NAME = "binary_phase_heat_treatment"
FIELDS = {
    "temperature_k": "K",
    "alpha_fraction": "1",
    "beta_fraction": "1",
    "alpha_b_mole_fraction": "1",
    "beta_b_mole_fraction": "1",
    "gibbs_j_mol": "J/mol",
}


def config_for(g, o):
    return HeatTreatmentConfig(**g, **o)


def target_for(s):
    return np.column_stack(
        (
            s.temperature_k[-1],
            1 - s.beta_fraction[-1],
            s.beta_fraction[-1],
            s.alpha_composition[-1],
            s.beta_composition[-1],
            s.gibbs_j_mol[-1],
        )
    )


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    s = solve_heat_treatment(c)
    mesh = brick_mesh(
        (np.linspace(0, c.half_thickness_m, c.cells + 1), [0, c.width_m], [0, c.length_m])
    )
    mesh.export(folder)
    q = np.column_stack((s.x_m, np.full(c.cells, c.width_m / 2), np.full(c.cells, c.length_m / 2)))
    y = target_for(s)
    np.savez_compressed(folder / "native_fields.npz", **asdict(s), query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle conservative half-slab thermal FV + exact binary Gibbs convex hull + Arrhenius relaxation",
                "configuration": asdict(c),
                "diagnostics": s.diagnostics(c),
                "scope": LIMITATIONS,
                "query": "Half-slab axial cell-centre; uniform transverse slab-average, computational brick envelope",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, q, y


def audit_native(path, g, o, q, target):
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        T = a["temperature_k"]
        gas = a["furnace_temperature_k"]
        b = a["beta_fraction"]
        xa = a["alpha_composition"]
        xb = a["beta_composition"]
        G = a["gibbs_j_mol"]
        stored_eq = a["beta_equilibrium"]
        eq_g = a["equilibrium_gibbs_j_mol"]
        if (
            t.shape != (3 * c.steps_per_stage + 1,)
            or not np.all(np.diff(t) > 0)
            or t[0] != 0
            or not np.isclose(t[-1], c.heat_duration_s + c.soak_duration_s + c.cool_duration_s)
            or any(
                v.shape != (len(t), c.cells) or not np.isfinite(v).all()
                for v in (T, b, xa, xb, G, stored_eq, eq_g)
            )
            or np.any((b < 0) | (b > 1) | (xa < 0) | (xa > 1) | (xb < 0) | (xb > 1))
        ):
            raise ValueError("incomplete or invalid phase histories")
        n = c.steps_per_stage
        expected_time = np.r_[
            np.linspace(0, c.heat_duration_s, n + 1),
            c.heat_duration_s + np.linspace(0, c.soak_duration_s, n + 1)[1:],
            c.heat_duration_s + c.soak_duration_s + np.linspace(0, c.cool_duration_s, n + 1)[1:],
        ]
        expected_gas = np.r_[
            np.linspace(c.initial_k, c.peak_furnace_k, n + 1),
            np.full(n, c.peak_furnace_k),
            np.linspace(c.peak_furnace_k, c.final_furnace_k, n + 1)[1:],
        ]
        if (
            gas.shape != expected_gas.shape
            or not np.allclose(t, expected_time, rtol=1e-10)
            or not np.allclose(gas, expected_gas, rtol=1e-10)
            or np.any(T < min(c.initial_k, c.final_furnace_k) - 1e-8)
            or np.any(T > c.peak_furnace_k + 1e-8)
            or not np.allclose(T[0], c.initial_k)
        ):
            raise ValueError("native thermal stage schedule/maximum principle failed")
        expected_q = np.column_stack(
            (
                (np.arange(c.cells) + 0.5) * c.half_thickness_m / c.cells,
                np.full(c.cells, c.width_m / 2),
                np.full(c.cells, c.length_m / 2),
            )
        )
        derived = np.column_stack((T[-1], 1 - b[-1], b[-1], xa[-1], xb[-1], G[-1]))
        if not np.allclose(q, expected_q, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, derived, rtol=1e-6, atol=1e-6
        ):
            raise ValueError("phase archive target/query reconstruction mismatch")
        mass = float(np.max(abs((1 - b) * xa + b * xb - c.bulk_b_mole_fraction)))
        dx = c.half_thickness_m / c.cells
        e = c.volumetric_heat_capacity_j_m3k * c.area_m2 * dx * T.sum(1)
        flux = c.area_m2 / (dx / 2 / c.conductivity_w_mk + 1 / c.film_w_m2k) * (gas - T[:, -1])
        ledger = np.r_[0.0, np.cumsum(np.diff(t) * flux[1:])]
        heat = float(np.max(abs(e - e[0] - ledger)) / max(np.max(abs(ledger)), 1.0))
        # Independent chemical-potential tangent and Gibbs evaluation.
        model = c.gibbs
        k = model.curvature_j_mol
        slope = (
            -model.entropy_j_mol_k
            * (T - model.transition_k)
            / (model.beta_minimum - model.alpha_minimum)
        )
        a0 = model.alpha_minimum + slope / k
        b0 = model.beta_minimum + slope / k
        eq = np.clip((c.bulk_b_mole_fraction - a0) / (b0 - a0), 0.0, 1.0)
        ca = np.minimum(a0, c.bulk_b_mole_fraction)
        cb = np.maximum(b0, c.bulk_b_mole_fraction)

        def ga(x):
            return 0.5 * k * (x - model.alpha_minimum) ** 2

        def gb(x):
            return 0.5 * k * (x - model.beta_minimum) ** 2 - model.entropy_j_mol_k * (
                T - model.transition_k
            )

        equilibrium = (1 - eq) * ga(ca) + eq * gb(cb)
        actual = (1 - b) * ga(xa) + b * gb(xb)
        if (
            not np.allclose(stored_eq, eq, atol=1e-10)
            or not np.allclose(eq_g, equilibrium, atol=1e-8)
            or not np.allclose(G, actual, atol=1e-8)
        ):
            raise ValueError("Gibbs reference mismatch")
        gap = float(np.min(actual - equilibrium))
        # Independently reconstruct the kinetic update in exponential survival form.
        rate = c.rate_at_reference_per_s * np.exp(
            -c.activation_energy_j_mol / 8.314462618 * (1 / T[1:] - 1 / c.reference_temperature_k)
        )
        survival = np.exp(-np.diff(t)[:, None] * rate)
        next_b = eq[1:] * (1 - survival) + b[:-1] * survival
        kinetic = float(max(np.max(abs(b[1:] - next_b)), np.max(abs(eq[0] - b[0]))))
        return mass, heat, gap, kinetic


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Binary solid-state equilibrium and heat treatment",
        domain="civil computational metallurgy",
        fields=FIELDS,
        field_scale=(1000.0, 1.0, 1.0, 1.0, 1.0, 1000.0),
        characteristic_length_m=0.2,
        geometry_params={
            "half_thickness_m": (0.012, 0.03),
            "width_m": (0.08, 0.12),
            "length_m": (0.15, 0.25),
        },
        operating_params={
            "bulk_b_mole_fraction": (0.22, 0.55),
            "peak_furnace_k": (1000.0, 1150.0),
            "heat_duration_s": (120.0, 250.0),
            "soak_duration_s": (100.0, 220.0),
            "cool_duration_s": (200.0, 450.0),
            "film_w_m2k": (120.0, 300.0),
            "rate_at_reference_per_s": (0.015, 0.065),
            "activation_energy_j_mol": (30000.0, 55000.0),
        },
        tolerance=0.18,
        reference={
            "name": "PINNeAPPle FV + exact two-phase binary Gibbs solver",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=m.points, normals=m.normals, query=q, target=y)

    return p, simulate
