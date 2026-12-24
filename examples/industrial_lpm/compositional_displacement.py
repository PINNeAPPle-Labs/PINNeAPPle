"""Native 1-D compositional and sensible thermal displacement LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.compositional_displacement import (
    LIMITATIONS,
    CompositionalConfig,
    solve_compositional,
)

from .continuous_casting import brick_mesh

CASE_NAME = "binary_compositional_displacement"
FIELDS = {
    "pressure_pa": "Pa",
    "temperature_k": "K",
    "co2_mole_fraction": "1",
    "vapor_fraction": "1",
    "liquid_co2_mole_fraction": "1",
    "vapor_co2_mole_fraction": "1",
}


def config_for(g, o):
    return CompositionalConfig(**g, **o)


def targets(r):
    return np.column_stack(
        (
            r.pressure_pa[-1],
            r.temperature_k[-1],
            r.co2_mole_fraction[-1],
            r.vapor_fraction[-1],
            r.liquid_co2_mole_fraction[-1],
            r.vapor_co2_mole_fraction[-1],
        )
    )


def query_for(c):
    side = np.sqrt(c.cross_section_m2)
    return np.column_stack(
        ((np.arange(c.cells) + 0.5) * c.dx, np.full(c.cells, side / 2), np.full(c.cells, side / 2))
    )


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    r = solve_compositional(c)
    side = np.sqrt(c.cross_section_m2)
    mesh = brick_mesh((np.linspace(0, c.length_m, c.cells + 1), [0, side], [0, side]))
    mesh.export(folder)
    q = query_for(c)
    target = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **asdict(r), query_m=q, target=target)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle binary Rachford–Rice / Darcy / conservative thermal-compositional upwind FV",
                "configuration": asdict(c),
                "diagnostics": r.diagnostics(c),
                "scope": LIMITATIONS,
                "query": "1-D slab centres, transverse averages; geometry bricks represent FV control volumes, not a multidimensional flow solution.",
                "phase_semantics": "Vapor fraction is model mole fraction and equal-volume closure; absent-phase compositions virtual normalized incipient phase; not measured physical CO2 dissolution.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, q, target


def audit_native(path, g, o, q, target):
    """Independently reconstruct phase closure and component/thermal FV ledgers."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        p = a["pressure_pa"]
        T = a["temperature_k"]
        z = a["co2_mole_fraction"]
        b = a["vapor_fraction"]
        x = a["liquid_co2_mole_fraction"]
        y = a["vapor_co2_mole_fraction"]
        flux = a["upwind_co2_flux_fraction"]
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
            or not np.isclose(t[-1], c.duration_s, rtol=1e-10)
            or any(
                v.shape != (len(t), c.cells) or not np.isfinite(v).all()
                for v in (p, T, z, b, x, y, flux)
            )
            or any(np.any((v < 0) | (v > 1)) for v in (z, b, x, y, flux))
            or not np.allclose(z[0], c.initial_co2_mole_fraction)
            or not np.allclose(T[0], c.initial_temperature_k)
            or np.any(p < c.outlet_pressure_pa)
            or np.any((T < 280) | (T > 400))
        ):
            raise ValueError("incomplete or nonphysical compositional histories")
        expected = np.column_stack((p[-1], T[-1], z[-1], b[-1], x[-1], y[-1]))
        if not np.allclose(q, query_for(c), rtol=1e-6, atol=1e-7) or not np.allclose(
            target, expected, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native compositional target reconstruction mismatch")
        # Independent binary-component lever rule and phase equilibrium.
        phase = float(np.max(abs((1 - b) * x + b * y - z)))
        k1, k2 = c.k_values(p, T)
        pair = (b > 1e-12) & (b < 1 - 1e-12)
        if np.any(pair):
            eq = max(
                float(np.max(abs(y[pair] - k1[pair] * x[pair]))),
                float(np.max(abs(1 - y[pair] - k2[pair] * (1 - x[pair])))),
            )
        else:
            eq = 0.0
        f0 = z * (k1 - 1) + (1 - z) * (k2 - 1)
        f1 = z * (k1 - 1) / k1 + (1 - z) * (k2 - 1) / k2
        if np.any(f0[b <= 1e-12] > 1e-10) or np.any(f1[b >= 1 - 1e-12] < -1e-10):
            raise ValueError("native flash endpoints unstable")
        # Reconstruct actual Darcy pressure and phase-weighted fractional flux.
        liquid = (1 - b) ** 2 / c.liquid_viscosity_pa_s
        vapor = b**2 / c.vapor_viscosity_pa_s
        mob = liquid + vapor
        f = (liquid * x + vapor * y) / mob
        if not np.allclose(f, flux, rtol=1e-10, atol=1e-12):
            raise ValueError("native fractional flow mismatch")
        drop = c.darcy_speed_m_s * c.dx / (c.permeability_m2 * mob)
        expected_p = c.outlet_pressure_pa + np.cumsum(drop[:, ::-1], axis=1)[:, ::-1] - 0.5 * drop
        pressure = float(np.max(abs(p - expected_p)) / c.outlet_pressure_pa)
        dt = np.diff(t)
        faces = c.flow_mol_s * np.column_stack((np.full(len(t), c.injection_co2_mole_fraction), f))
        increments = dt[:, None] * (faces[:-1, :-1] - faces[:-1, 1:])
        component_step = float(np.max(abs(np.diff(z, axis=0) - increments / c.cell_moles)))
        co2in = np.r_[0.0, np.cumsum(dt * faces[:-1, 0])]
        co2out = np.r_[0.0, np.cumsum(dt * faces[:-1, -1])]
        total = np.r_[0.0, np.cumsum(dt * c.flow_mol_s)]
        inventory = z.sum(1) * c.cell_moles
        oil_inventory = (1 - z).sum(1) * c.cell_moles
        co2res = inventory - inventory[0] - co2in + co2out
        oilres = oil_inventory - oil_inventory[0] - (total - co2in) + (total - co2out)
        component = float(max(np.max(abs(co2res)), np.max(abs(oilres))) / (c.cell_moles * c.cells))
        # Independent sensible heat balance from declared face temperatures,
        # including actual rock exchange to an external fixed-temperature bath.
        heat_rate = c.cross_section_m2 * c.darcy_speed_m_s * c.fluid_heat_capacity_j_m3k
        heat_faces = heat_rate * np.column_stack((np.full(len(t), c.injection_temperature_k), T))
        rock = c.rock_exchange_w_m3k * c.cell_volume_m3 * (c.rock_temperature_k - T)
        storage = c.bulk_heat_capacity_j_m3k * c.cell_volume_m3
        next_T = (
            T[:-1]
            + dt[:, None] * (heat_faces[:-1, :-1] - heat_faces[:-1, 1:] + rock[:-1]) / storage
        )
        thermal_step = float(np.max(abs(next_T - T[1:])) / max(c.initial_temperature_k, 1.0))
        hi = np.r_[0.0, np.cumsum(dt * heat_faces[:-1, 0])]
        ho = np.r_[0.0, np.cumsum(dt * heat_faces[:-1, -1])]
        hr = np.r_[0.0, np.cumsum(dt * rock[:-1].sum(1))]
        e = T.sum(1) * storage
        thermal = float(np.max(abs(e - e[0] - hi + ho - hr)) / abs(e[0]))
        for key, val in (
            ("cumulative_in_co2_mol", co2in),
            ("cumulative_out_co2_mol", co2out),
            ("cumulative_in_total_mol", total),
            ("cumulative_out_total_mol", total),
            ("co2_inventory_mol", inventory),
            ("cumulative_in_heat_j", hi),
            ("cumulative_out_heat_j", ho),
            ("cumulative_rock_heat_j", hr),
            ("sensible_inventory_j", e),
        ):
            if not np.allclose(a[key], val, rtol=1e-10, atol=0.001):
                raise ValueError("native cumulative compositional/thermal ledger mismatch")
        return phase, eq, pressure, max(component, component_step), max(thermal, thermal_step)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Binary compositional displacement and sensible thermal transport",
        domain="civil reservoir engineering",
        fields=FIELDS,
        field_scale=(1e7, 350.0, 1.0, 1.0, 1.0, 1.0),
        characteristic_length_m=80.0,
        geometry_params={
            "length_m": (60.0, 90.0),
            "cross_section_m2": (15.0, 25.0),
            "porosity": (0.18, 0.28),
            "permeability_m2": (6e-13, 1.2e-12),
        },
        operating_params={
            "outlet_pressure_pa": (8e6, 1e7),
            "darcy_speed_m_s": (1.8e-6, 3e-6),
            "injected_pore_volumes": (0.45, 0.80),
            "injection_co2_mole_fraction": (0.75, 0.95),
            "injection_temperature_k": (310.0, 335.0),
        },
        tolerance=0.18,
        reference={
            "name": "PINNeAPPle binary flash/pressure/sensible heat FV",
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
