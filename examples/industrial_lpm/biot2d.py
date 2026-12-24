"""Native 2D coupled Biot LPM and independently assembled element replay."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.biot2d import SCOPE, Biot2DConfig, grid, material, solve_biot2d

from .continuous_casting import brick_mesh

CASE_NAME = "layered_biot_2d"
FIELDS = {
    "pressure_pa": "Pa",
    "horizontal_displacement_m": "m",
    "vertical_displacement_m": "m",
    "horizontal_strain": "1",
    "vertical_strain": "1",
    "engineering_shear_strain": "1",
    "effective_compression_increment_pa": "Pa",
    "fluid_content_increment": "1",
    "peak_compaction_m": "m",
}


def config_for(g, o):
    return Biot2DConfig(**g, **o)


def query_for(c, nodes, tri):
    xz = nodes[tri].mean(1)
    return np.column_stack([xz[:, 0], np.full(len(xz), c.thickness_m / 2), xz[:, 1]])


def target_for(c, tri, p, u, strain, eff, fluid):
    uc = u[:, tri].mean(2)
    return np.column_stack(
        [
            c.initial_pressure_pa + p[-1, tri].mean(1),
            uc[-1, :, 0],
            uc[-1, :, 1],
            strain[-1, :, 0],
            strain[-1, :, 1],
            strain[-1, :, 2],
            -eff[-1, :, 1],
            fluid[-1],
            np.max(-uc[:, :, 1], axis=0),
        ]
    )


def archive_native(c, r, sys, folder):
    m = brick_mesh(
        (
            np.linspace(0, c.length_m, c.nx + 1),
            [0.0, c.thickness_m],
            np.linspace(0, c.height_m, c.nz + 1),
        )
    )
    m.export(folder)
    q = query_for(c, sys.nodes, sys.triangles)
    y = target_for(
        c,
        sys.triangles,
        r.pressure_increment_pa,
        r.displacement_m,
        r.strain,
        r.effective_stress_pa,
        r.fluid_content,
    )
    np.savez_compressed(
        folder / "native_fields.npz",
        **asdict(r),
        nodes_xz_m=sys.nodes,
        triangles=sys.triangles,
        query_m=q,
        target=y,
        permeability_m2=sys.permeability,
        pressure_fixed=sys.pressure_fixed,
        displacement_fixed=sys.displacement_fixed,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle coupled sparse 2D triangular plane-strain Biot FE",
                "configuration": asdict(c),
                "diagnostics": r.diagnostics(c, sys),
                "scope": SCOPE,
                "query": "Actual triangle centroids in x-z plane embedded at fixed mid-thickness; brick surface is physical envelope, triangle topology stored separately.",
                "sign_convention": "Positive tensile stress/strain/displacement; effective compression output=-effective vertical stress increment. Positive pressure reaction injected volume, negative outflow.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return m, q, y


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    r, sys = solve_biot2d(c)
    return archive_native(c, r, sys, folder)


def independent_geometry(c):
    nodes, tri, ids = grid(c)
    xyz = nodes[tri]
    x = xyz[:, :, 0]
    z = xyz[:, :, 1]
    twice = (x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])
    gx = (np.roll(z, -1, axis=1) - np.roll(z, -2, axis=1)) / twice[:, None]
    gz = (np.roll(x, -2, axis=1) - np.roll(x, -1, axis=1)) / twice[:, None]
    return nodes, tri, ids, twice / 2, np.stack((gx, gz), axis=2)


def audit_config(path, c, q, target):
    nodes, tri, ids, area, grad = independent_geometry(c)
    _, k, S, alpha, D = material(c, nodes[tri].mean(1))
    vol = area * c.thickness_m
    fixed = np.unique(np.r_[2 * ids[0], 2 * ids[-1], 2 * ids[:, 0] + 1])
    top = ids[:, -1]
    pd = top[np.abs(nodes[top, 0] - c.length_m / 2) <= c.drain_fraction * c.length_m / 2 + 1e-10]
    uf = np.setdiff1d(np.arange(2 * len(nodes)), fixed)
    pf = np.setdiff1d(np.arange(len(nodes)), pd)
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        pb = a["drain_pressure_increment_pa"]
        L = a["load_increment_pa"]
        p = a["pressure_increment_pa"]
        u = a["displacement_m"]
        e = a["strain"]
        eff = a["effective_stress_pa"]
        tot = a["total_stress_pa"]
        fluid = a["fluid_content"]
        flux = a["darcy_flux_m_s"]
        mr = a["mechanical_reaction_n"]
        fr = a["fluid_reaction_m3"]
        N = len(t)
        ne = len(tri)
        nn = len(nodes)
        if (
            t.shape != (3 * c.steps_per_stage + 1,)
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
            or p.shape != (N, nn)
            or u.shape != (N, nn, 2)
            or mr.shape != (N, 2 * nn)
            or fr.shape != (N, nn)
            or e.shape != (N, ne, 3)
            or eff.shape != e.shape
            or tot.shape != e.shape
            or fluid.shape != (N, ne)
            or flux.shape != (N, ne, 2)
            or not all(
                np.isfinite(v).all() for v in (t, p, u, mr, fr, e, eff, tot, fluid, flux, pb, L)
            )
            or not np.array_equal(a["triangles"], tri)
            or not np.allclose(a["nodes_xz_m"], nodes)
            or not np.array_equal(a["pressure_fixed"], pd)
            or not np.array_equal(a["displacement_fixed"], fixed)
            or not np.allclose(a["permeability_m2"], k, rtol=1e-12, atol=0)
            or np.max(abs(e)) > 0.025
            or np.min(c.initial_pressure_pa + p) <= 0
        ):
            raise ValueError("native Biot 2D archive invalid")
        count = c.steps_per_stage
        times = np.r_[
            np.linspace(0, c.ramp_s, count + 1),
            c.ramp_s + np.linspace(0, c.hold_s, count + 1)[1:],
            c.ramp_s + c.hold_s + np.linspace(0, c.recovery_s, count + 1)[1:],
        ]
        expected_pb = np.r_[
            np.linspace(0, -c.depletion_pa, count + 1),
            np.full(count, -c.depletion_pa),
            np.linspace(-c.depletion_pa, c.recovery_fraction * c.depletion_pa, count + 1)[1:],
        ]
        expected_L = np.r_[
            np.linspace(0, c.load_increment_pa, count + 1), np.full(2 * count, c.load_increment_pa)
        ]
        if (
            not np.allclose(t, times)
            or not np.allclose(pb, expected_pb)
            or not np.allclose(L, expected_L)
            or not np.allclose(p[0], 0)
            or not np.allclose(u[0], 0)
        ):
            raise ValueError("native Biot 2D schedule mismatch")
        if not np.allclose(p[:, pd], pb[:, None], rtol=1e-10, atol=1e-8) or not np.allclose(
            u.reshape(N, -1)[:, fixed], 0, atol=1e-12
        ):
            raise ValueError("native Biot 2D Dirichlet boundary mismatch")
        # Independently reconstruct tensor gradients from actual P1 nodal values.
        gu = np.einsum("teiv,eia->teva", u[:, tri], grad)
        strain = np.stack(
            [gu[:, :, 0, 0], gu[:, :, 1, 1], gu[:, :, 0, 1] + gu[:, :, 1, 0]], axis=-1
        )
        pavg = p[:, tri].mean(2)
        effective = np.einsum("eij,tej->tei", D, strain)
        total = effective.copy()
        total[:, :, :2] -= alpha[None, :, None] * pavg[:, :, None]
        zeta = S * pavg + alpha * (strain[:, :, 0] + strain[:, :, 1])
        darcy = -k[None, :, None] / c.viscosity_pa_s * np.einsum("tei,eia->tea", p[:, tri], grad)
        scales = (
            1.0,
            max(c.depletion_pa, c.load_increment_pa),
            max(c.depletion_pa, c.load_increment_pa),
            1.0,
            1.0,
        )
        constitutive = float(
            max(
                np.max(abs(v - w)) / scale
                for v, w, scale in zip(
                    (strain, effective, total, zeta, darcy),
                    (e, eff, tot, fluid, flux),
                    scales,
                    strict=True,
                )
            )
        )
        if constitutive > 1e-9:
            raise ValueError("native Biot 2D strain/stress/fluid/flux mismatch")
        expected = target_for(c, tri, p, u, strain, effective, zeta)
        if not np.allclose(q, query_for(c, nodes, tri), rtol=1e-6, atol=1e-6) or not np.allclose(
            target, expected, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native Biot 2D target reconstruction mismatch")
        # Assemble each element's weak nodal force from physical total stress.
        nodal = np.zeros((N, nn, 2))
        applied = np.zeros_like(nodal)
        applied[:, top, 1] = -L[:, None] * c.thickness_m * c.length_m / c.nx
        applied[:, [top[0], top[-1]], 1] *= 0.5
        sx = total[:, :, 0, None] * grad[None, :, :, 0] + total[:, :, 2, None] * grad[None, :, :, 1]
        sz = total[:, :, 2, None] * grad[None, :, :, 0] + total[:, :, 1, None] * grad[None, :, :, 1]
        for j in range(3):
            for component, stress in enumerate((sx, sz)):
                np.add.at(nodal[:, :, component], (slice(None), tri[:, j]), stress[:, :, j] * vol)
        reaction = nodal - applied
        fscale = max(
            float(np.max(abs(L))) * c.length_m * c.thickness_m,
            float(np.max(np.linalg.norm(reaction, axis=2).sum(1))),
            1.0,
        )
        residual_force = max(
            float(np.max(abs(reaction.reshape(N, -1) - mr)) / fscale),
            float(np.max(abs(reaction.reshape(N, -1)[:, uf])) / fscale),
        )
        total_reaction = applied + reaction
        balance_force = float(np.max(np.linalg.norm(total_reaction.sum(1), axis=1)) / fscale)
        moment = float(
            np.max(
                abs(
                    (
                        nodes[None, :, 0] * total_reaction[:, :, 1]
                        - nodes[None, :, 1] * total_reaction[:, :, 0]
                    ).sum(1)
                )
            )
            / (fscale * max(c.length_m, c.height_m))
        )
        # Consistent element storage (V/12 diag factor 2), volumetric-strain
        # increment, and Darcy flux weak mass term.
        dp = np.diff(p, axis=0)[:, tri]
        ddiv = np.diff(strain[:, :, 0] + strain[:, :, 1], axis=0)
        local_storage = (dp + dp.sum(2, keepdims=True)) * S[None, :, None] * vol[None, :, None] / 12
        local_coupling = ddiv[:, :, None] * alpha[None, :, None] * vol[None, :, None] / 3
        local_flow = (
            -np.diff(t)[:, None, None]
            * np.einsum("tea,eia->tei", darcy[1:], grad)
            * vol[None, :, None]
        )
        assembled = np.zeros((N - 1, nn))
        terms = local_storage + local_coupling + local_flow
        for j in range(3):
            np.add.at(assembled, (slice(None), tri[:, j]), terms[:, :, j])
        inventory = zeta @ vol
        scale = max(float(np.max(abs(inventory))), float(np.sum(abs(fr[1:].sum(1)))), 1e-12)
        flux_residual = float(
            max(np.max(abs(assembled - fr[1:])), np.max(abs(assembled[:, pf]))) / scale
        )
        mass = float(
            np.max(abs(inventory[1:] - inventory[0] - np.cumsum(assembled.sum(1)))) / scale
        )
        if max(constitutive, residual_force, balance_force, moment, flux_residual, mass) > 1e-8:
            raise ValueError("native Biot 2D force or fluid recurrence failed")
        return tuple(
            float(v)
            for v in (constitutive, max(residual_force, balance_force), moment, flux_residual, mass)
        )


def audit_native(path, g, o, q, target):
    return audit_config(path, config_for(g, o), q, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Layered 2D plane-strain coupled Biot reservoir",
        domain="civil reservoir geomechanics",
        fields=FIELDS,
        field_scale=(1e7, 0.01, 0.01, 0.001, 0.001, 0.001, 3e6, 0.001, 0.01),
        characteristic_length_m=40.0,
        geometry_params={
            "length_m": (36.0, 44.0),
            "height_m": (18.0, 22.0),
            "thickness_m": (4.0, 6.0),
            "layer_stiffness_ratio": (1.3, 2.0),
            "layer_permeability_ratio": (2.0, 4.0),
            "lateral_heterogeneity": (0.08, 0.18),
            "drain_fraction": (0.4, 0.7),
        },
        operating_params={
            "young_modulus_pa": (4.2e9, 5.8e9),
            "poisson_ratio": (0.24, 0.3),
            "biot_alpha": (0.68, 0.88),
            "storage_pa_inv": (1.8e-10, 2.6e-10),
            "permeability_m2": (1.5e-15, 2.5e-15),
            "depletion_pa": (2.4e6, 3.6e6),
            "load_increment_pa": (0.35e6, 0.7e6),
            "recovery_fraction": (0.08, 0.20),
        },
        tolerance=0.20,
        reference={
            "name": "Native coupled sparse plane-strain Biot P1 FE",
            "implements": "solver",
            "provenance": SCOPE,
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
