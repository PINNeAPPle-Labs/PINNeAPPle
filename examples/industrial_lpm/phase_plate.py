"""Full-section 2D latent heat treatment LPM and independent native audit."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.phase_plate import (
    LIMITATIONS,
    PhasePlateConfig,
    solve_phase_plate,
    stable_dt,
)
from pinneapple_simulation.metallurgy.tdb_equilibrium import SYNTHETIC_TDB, binary_tdb_equilibrium

from .continuous_casting import brick_mesh

CASE_NAME = "binary_phase_heat_treatment_refined"
FIELDS = {
    "temperature_k": "K",
    "peak_temperature_k": "K",
    "alpha_fraction": "1",
    "beta_fraction": "1",
    "alpha_b_mole_fraction": "1",
    "beta_b_mole_fraction": "1",
    "latent_inventory_density_j_m3": "J/m3",
}


def config_for(g, o):
    return PhasePlateConfig(**g, **o)


def targets(c, T, beta):
    a, b, _ = c.gibbs.constrained_partition(T[-1], c.bulk_b_mole_fraction, beta[-1])
    return np.column_stack(
        (
            T[-1].ravel(),
            T.max(0).ravel(),
            1 - beta[-1].ravel(),
            beta[-1].ravel(),
            a.ravel(),
            b.ravel(),
            c.latent_heat_j_m3 * beta[-1].ravel(),
        )
    )


def simulate_native(g, o, folder, *, config=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o) if config is None else config
    r = solve_phase_plate(c)
    x, z = c.axes
    mesh = brick_mesh((x, [0, c.length_m], z))
    mesh.export(folder)
    q = mesh.nodes[mesh.cells].mean(1)
    y = targets(c, r.temperature_k, r.beta_fraction)
    np.savez_compressed(folder / "native_fields.npz", **asdict(r), query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle actual full-section 2-D explicit conservative conduction + local coupled latent inversion",
                "configuration": asdict(c),
                "diagnostics": r.diagnostics(c),
                "scope": LIMITATIONS,
                "query": "Actual 2-D FV control-volume centres, uniform along extrusion length; not a 3-D heat field.",
                "phase_semantics": "BinaryGibbs illustrative constrained partition; absent-phase compositions virtual, not measured.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, q, y


def audit_native(path, g, o, q, target, *, config=None):
    """Independent cell energy, kinetic and phase composition reconstruction."""
    c = config_for(g, o) if config is None else config
    x, z = c.axes
    mesh = brick_mesh((x, [0, c.length_m], z))
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        T = a["temperature_k"]
        b = a["beta_fraction"]
        bath = a["bath_temperature_k"]
        rate = a["face_heat_rate_w"]
        ledger = a["cumulative_face_heat_j"]
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
            or not np.isclose(t[-1], c.heat_duration_s + c.soak_duration_s + c.cool_duration_s)
            or not np.all(np.diff(t) <= stable_dt(c) * (1 + 1e-9))
            or T.shape != (len(t), c.nx, c.nz)
            or b.shape != T.shape
            or rate.shape != (len(t), 4)
            or ledger.shape != rate.shape
            or bath.shape != rate.shape
            or not all(np.isfinite(v).all() for v in (T, b, bath, rate, ledger))
            or np.any((b < 0) | (b > 1))
            or not np.allclose(T[0], c.initial_k)
            or np.any((T < c.gibbs.min_temperature_k) | (T > c.gibbs.max_temperature_k))
        ):
            raise ValueError("invalid latent plate native history")
        gas = np.interp(
            t,
            [0, c.heat_duration_s, c.heat_duration_s + c.soak_duration_s, t[-1]],
            [c.initial_k, c.peak_furnace_k, c.peak_furnace_k, c.final_furnace_k],
        )
        expected_bath = gas[:, None] + np.array(
            [0, c.bottom_offset_k, c.left_offset_k, c.right_offset_k]
        )
        if not np.allclose(bath, expected_bath, rtol=1e-9, atol=1e-8):
            raise ValueError("native plate film schedule mismatch")
        expected = targets(c, T, b)
        if not np.allclose(
            q, mesh.nodes[mesh.cells].mean(1), rtol=1e-6, atol=1e-8
        ) or not np.allclose(target, expected, rtol=1e-6, atol=1e-7):
            raise ValueError("native latent plate target reconstruction mismatch")
        phase = float(
            np.max(
                abs(
                    expected[:, 2] * expected[:, 4]
                    + expected[:, 3] * expected[:, 5]
                    - c.bulk_b_mole_fraction
                )
            )
        )
        # Independent latent recurrence using raw T and explicit prior rate.
        g0 = c.gibbs
        slope = -g0.entropy_j_mol_k * (T - g0.transition_k) / (g0.beta_minimum - g0.alpha_minimum)
        a0 = g0.alpha_minimum + slope / g0.curvature_j_mol
        eq = np.clip((c.bulk_b_mole_fraction - a0) / (g0.beta_minimum - g0.alpha_minimum), 0.0, 1.0)
        dt = np.diff(t)
        rate_k = c.rate_at_reference_per_s * np.exp(
            -c.activation_energy_j_mol / 8.314462618 * (1 / T[:-1] - 1 / c.reference_temperature_k)
        )
        survive = np.exp(-dt[:, None, None] * rate_k)
        b_next = survive * b[:-1] + (1 - survive) * eq[1:]
        kinetics = float(max(np.max(abs(b[1:] - b_next)), np.max(abs(b[0] - eq[0]))))
        # Reconstruct cell enthalpy and actual independent face heat flux.
        V = c.volume
        dx, dz = c.spacing
        K = c.conductivity_w_mk
        H = c.volumetric_heat_capacity_j_m3k * T + c.latent_heat_j_m3 * b
        xold = T[:-1]
        bathmid = 0.5 * (bath[:-1] + bath[1:])
        heat = np.zeros_like(xold)
        conductive_x = K * V / dx**2 * (xold[:, :-1, :] - xold[:, 1:, :])
        heat[:, :-1, :] -= conductive_x
        heat[:, 1:, :] += conductive_x
        conductive_z = K * V / dz**2 * (xold[:, :, :-1] - xold[:, :, 1:])
        heat[:, :, :-1] -= conductive_z
        heat[:, :, 1:] += conductive_z
        actual = []
        for j, (idx, h, d) in enumerate(
            (
                (np.s_[:, :, -1], c.top_film_w_m2k, dz),
                (np.s_[:, :, 0], c.bottom_film_w_m2k, dz),
                (np.s_[:, 0, :], c.left_film_w_m2k, dx),
                (np.s_[:, -1, :], c.right_film_w_m2k, dx),
            )
        ):
            G = 0.0 if h == 0 else (V / d) / (d / (2 * K) + 1 / h)
            flux = G * (bathmid[:, j, None] - xold[idx])
            heat[idx] += flux
            actual.append(flux.sum(1))
        powers = np.vstack((np.zeros(4), np.column_stack(actual)))
        cumulative = np.vstack((np.zeros(4), np.cumsum(dt[:, None] * powers[1:], axis=0)))
        sensible = c.volumetric_heat_capacity_j_m3k * V * T.sum((1, 2))
        latent = c.latent_heat_j_m3 * V * b.sum((1, 2))
        if (
            not np.allclose(rate, powers, rtol=1e-9, atol=1e-8)
            or not np.allclose(ledger, cumulative, rtol=1e-9, atol=1e-8)
            or not np.allclose(a["sensible_inventory_j"], sensible, rtol=1e-9, atol=1e-8)
            or not np.allclose(a["latent_inventory_j"], latent, rtol=1e-9, atol=1e-8)
        ):
            raise ValueError("native sensible/latent energy ledger mismatch")
        local = V * np.diff(H, axis=0) - dt[:, None, None] * heat
        heat_scale = max(np.max(abs(V * H)), 1.0)
        step = float(np.max(abs(local)) / heat_scale)
        h = sensible + latent
        resid = h - h[0] - cumulative.sum(1)
        closure = float(
            np.max(abs(resid))
            / max(
                np.max(abs(h - h[0])),
                np.max(abs(cumulative).sum(1)),
                np.max(abs(sensible - sensible[0]) + abs(latent - latent[0])),
                1.0,
            )
        )
        return phase, kinetics, max(step, closure)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Refined 2D latent-coupled binary heat treatment",
        domain="civil metallurgy",
        fields=FIELDS,
        field_scale=(1000.0, 1000.0, 1.0, 1.0, 1.0, 1.0, 2e8),
        characteristic_length_m=0.2,
        geometry_params={
            "width_m": (0.08, 0.12),
            "thickness_m": (0.03, 0.05),
            "length_m": (0.15, 0.25),
        },
        operating_params={
            "bulk_b_mole_fraction": (0.25, 0.5),
            "peak_furnace_k": (1000.0, 1150.0),
            "heat_duration_s": (120.0, 240.0),
            "soak_duration_s": (100.0, 200.0),
            "cool_duration_s": (220.0, 400.0),
            "top_film_w_m2k": (180.0, 260.0),
            "bottom_film_w_m2k": (80.0, 160.0),
            "latent_heat_j_m3": (1.5e8, 2.5e8),
            "rate_at_reference_per_s": (0.02, 0.06),
        },
        tolerance=0.18,
        reference={
            "name": "Native full-section 2D latent thermal/kinetic FV",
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


def run_convergence(folder, g, o):
    """Identical physical input, common step cap for mesh study, then finer time."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    fine = replace(c, nx=24, nz=18)
    shared = stable_dt(fine)
    configs = {
        "coarse": replace(c, nx=8, nz=6, max_dt_s=shared),
        "medium": replace(c, nx=16, nz=12, max_dt_s=shared),
        "fine": replace(fine, max_dt_s=shared),
        "medium_time_refined": replace(c, nx=16, nz=12, max_dt_s=shared / 2),
    }
    results = {}
    for label, conf in configs.items():
        p = folder / label
        m, q, y = simulate_native(g, o, p, config=conf)
        phase, kin, energy = audit_native(p / "native_fields.npz", g, o, q, y, config=conf)
        meta = json.loads((p / "provenance.json").read_text())
        results[label] = {
            "cells": len(m.cells),
            "nx": conf.nx,
            "nz": conf.nz,
            "step_cap_s": conf.max_dt_s,
            "mean_final_temperature_k": float(y[:, 0].mean()),
            "mean_final_beta_fraction": float(y[:, 3].mean()),
            **meta["diagnostics"],
            "audited_energy": energy,
            "audited_kinetic": kin,
            "audited_phase": phase,
        }
        (folder / "partial.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    changes = {}
    for a, b in (("coarse", "medium"), ("medium", "fine"), ("medium", "medium_time_refined")):
        changes[a + "_to_" + b] = {
            key: abs(results[a][key] - results[b][key]) / max(abs(results[b][key]), 1e-12)
            for key in (
                "mean_final_temperature_k",
                "mean_final_beta_fraction",
                "maximum_temperature_k",
                "max_latent_inventory_change_j",
            )
        }
    result = {
        "native": results,
        "relative_changes": changes,
        "scope": "Identical synthetic material/thermal parameters; common explicit step cap for spatial study; independent time refinement.",
    }
    (folder / "convergence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def run_tdb_demo(folder):
    """Actual optional synthetic TDB equilibrium table and thermally coupled demo."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    tdb = folder / "synthetic_binary.tdb"
    tdb.write_text(SYNTHETIC_TDB)
    r = binary_tdb_equilibrium(
        tdb, "AL", "NI", ("ALPHA", "BETA"), np.linspace(600.0, 1200.0, 31), 0.34
    )
    np.savez_compressed(
        folder / "tdb_equilibrium.npz",
        temperature_k=r.temperature_k,
        phase_amounts=r.amounts,
        phase_b_component_amounts=r.b_component_amounts,
        phase_b_composition=r.b_composition,
        gibbs_energy_j_mol=r.gibbs_energy_j_mol,
    )
    table = r.phase_table("BETA")
    c = PhasePlateConfig(nx=8, nz=6)
    result = solve_phase_plate(c, table=table)
    np.savez_compressed(folder / "tdb_coupled_fields.npz", **asdict(result))
    report = {
        "database_sha256": r.database_sha256,
        "pycalphad_version": r.pycalphad_version,
        "phase_sum_residual": float(np.max(abs(r.amounts.sum(1) - 1))),
        "bulk_b_residual": float(
            np.max(abs(r.b_component_amounts.sum(1) - r.bulk_b_mole_fraction))
        ),
        "diagnostics": result.diagnostics(c),
        "scope": "Actual pycalphad synthetic TDB equilibrium; interpolated beta fraction drives illustrative enthalpy/kinetics only. No nonequilibrium TDB composition or real material calibration.",
    }
    (folder / "tdb_demo.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
