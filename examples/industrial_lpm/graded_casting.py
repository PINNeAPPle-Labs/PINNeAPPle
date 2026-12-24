"""3-D conservative steel billet casting thermal reference and LPM adapter."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.continuous_casting import ZONE_NAMES
from pinneapple_simulation.metallurgy.graded_casting import (
    GradedCastingConfig,
    solve_graded_casting,
)

from .continuous_casting import brick_mesh

CASE_NAME = "steel_casting_graded"
FIELDS = {"temperature_k": "K", "liquid_fraction": "1"}
SHAPE = (16, 16, 40)


def config_for(g, o):
    # Inlet and initial domain temperature are deliberately linked for the campaign,
    # not an artificial independent geometry effect or unfilled startup simulation.
    return GradedCastingConfig(
        **g,
        **o,
        nx=SHAPE[0],
        ny=SHAPE[1],
        nz=SHAPE[2],
        initial_temperature_k=o["inlet_temperature_k"],
    )


def native_fields(g, o, folder):
    folder = Path(folder)
    c = config_for(g, o)
    result = solve_graded_casting(c)
    mesh = brick_mesh(result.axes_m)
    query = result.coordinates_m.reshape(-1, 3)
    if not np.allclose(mesh.nodes[mesh.cells].mean(axis=1), query, rtol=0, atol=1e-12):
        raise ValueError("native finite-volume coordinates and hexahedra not aligned")
    if not np.allclose(mesh.volumes, result.cell_volumes_m3.ravel(), rtol=1e-10, atol=1e-14):
        raise ValueError("native hexahedron volumes disagree with FV mesh")
    target = np.column_stack((result.temperature_k[-1].ravel(), result.liquid_fraction[-1].ravel()))
    folder.mkdir(parents=True, exist_ok=False)
    mesh.export(folder)
    archive_fields(result, folder / "native_fields.npz", query, target)
    meta = {
        "solver": "PINNeAPPle native graded 3-D explicit finite-volume enthalpy transport",
        "solver_module": "pinneapple_simulation.metallurgy.graded_casting",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "boundary": "Axial advective inlet/out, zero axial diffusive flux; spatially varying area-average wall films with exact segment overlap and half-cell resistance",
        "query_semantics": "Native Eulerian hexahedron cell centers, temperature and equilibrium liquid mass fraction at final time",
        "diagnostics": result.diagnostics(),
        "limitations": result.diagnostics()["limitations"],
        "physics_validation": "Native energy/constitutive closure and independent numerical tests; no experimental casting validation",
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, query, target


def archive_fields(result, path, query, target):
    np.savez_compressed(
        path,
        x_edges_m=result.axes_m[0],
        y_edges_m=result.axes_m[1],
        z_edges_m=result.axes_m[2],
        time_s=result.time_s,
        enthalpy_j_kg=result.enthalpy_j_kg,
        temperature_k=result.temperature_k,
        liquid_fraction=result.liquid_fraction,
        total_energy_j=result.total_energy_j,
        cumulative_advective_in_j=result.cumulative_advective_in_j,
        cumulative_advective_out_j=result.cumulative_advective_out_j,
        cumulative_wall_heat_out_j=result.cumulative_wall_heat_out_j,
        step_time_s=result.step_time_s,
        face_heat_rate_w=result.face_heat_rate_w,
        advective_heat_rate_w=result.advective_heat_rate_w,
        x_lo_k=result.x_lo_k,
        x_hi_k=result.x_hi_k,
        y_lo_k=result.y_lo_k,
        y_hi_k=result.y_hi_k,
        outlet_h_j_kg=result.outlet_h_j_kg,
        zone_names=np.array(ZONE_NAMES),
        relative_residual=result.relative_residual,
        lpm_query_m=query,
        lpm_target=target,
    )


def audit_native_energy(path, g, o, query, target):
    """Recompute raw boundary enthalpy/zone powers and independent storage closure.

    Never trust a serialized solver closure scalar. Native targets must also
    reconstruct from archived history at final time, and phase fractions must
    agree with the declared enthalpy law at every stored time.
    """
    return audit_config(path, config_for(g, o), query, target)


def audit_config(path, c, query, target):
    with np.load(path, allow_pickle=False) as d:
        x, y, z = (d[f"{axis}_edges_m"] for axis in "xyz")
        times = d["time_s"]
        ts = d["step_time_s"]
        H, T, f = d["enthalpy_j_kg"], d["temperature_k"], d["liquid_fraction"]
        sx0, sx1, sy0, sy1, eh = (
            d[name] for name in ("x_lo_k", "x_hi_k", "y_lo_k", "y_hi_k", "outlet_h_j_kg")
        )
        fw, aw = d["face_heat_rate_w"], d["advective_heat_rate_w"]
        claimed_in = d["cumulative_advective_in_j"]
        claimed_out = d["cumulative_advective_out_j"]
        claimed_wall = d["cumulative_wall_heat_out_j"]
        archived_q, archived_t = d["lpm_query_m"], d["lpm_target"]
    if not all(
        np.isfinite(a).all()
        for a in (
            x,
            y,
            z,
            times,
            ts,
            H,
            T,
            f,
            sx0,
            sx1,
            sy0,
            sy1,
            eh,
            fw,
            aw,
            claimed_in,
            claimed_out,
            claimed_wall,
            archived_q,
            archived_t,
        )
    ):
        raise ValueError("nonfinite native casting evidence")
    shape = (c.snapshots, c.nx, c.ny, c.nz)
    n = len(ts) - 1
    if (
        H.shape != shape
        or T.shape != shape
        or f.shape != shape
        or sx0.shape != (n, c.ny, c.nz)
        or sx1.shape != sx0.shape
        or sy0.shape != (n, c.nx, c.nz)
        or sy1.shape != sy0.shape
        or eh.shape != (n, c.nx, c.ny)
        or fw.shape != (n, 3)
        or aw.shape != (n, 2)
        or claimed_in.shape != (c.snapshots,)
        or claimed_out.shape != claimed_in.shape
        or claimed_wall.shape != (c.snapshots, 3)
        or ts.ndim != 1
        or np.any(np.diff(ts) <= 0)
        or not all(
            np.allclose(
                a,
                length
                * (
                    np.linspace(0, 1, nn + 1)
                    - (c.transverse_grading if ii < 2 else 0)
                    * np.sin(2 * np.pi * np.linspace(0, 1, nn + 1))
                    / (2 * np.pi)
                ),
                rtol=0,
                atol=1e-12,
            )
            for ii, (a, length, nn) in enumerate(
                ((x, c.width_m, c.nx), (y, c.thickness_m, c.ny), (z, c.length_m, c.nz))
            )
        )
        or not np.allclose(times, np.linspace(0, c.duration_s, c.snapshots), rtol=0, atol=1e-10)
        or not np.isclose(ts[[0, -1]], [0.0, c.duration_s], atol=1e-10, rtol=0).all()
    ):
        raise ValueError("invalid native casting mesh, time or archival shapes")
    dt = np.diff(ts)
    ids = np.searchsorted(ts, times - 1e-9)
    if not np.allclose(ts[ids], times, rtol=0, atol=1e-9):
        raise ValueError("snapshot times are not actual step times")
    if not (
        np.allclose(sx0[ids[:-1]], T[:-1, 0, :, :])
        and np.allclose(sx1[ids[:-1]], T[:-1, -1, :, :])
        and np.allclose(sy0[ids[:-1]], T[:-1, :, 0, :])
        and np.allclose(sy1[ids[:-1]], T[:-1, :, -1, :])
        and np.allclose(eh[ids[:-1]], H[:-1, :, :, -1])
    ):
        raise ValueError("raw step boundary samples inconsistent with snapshot states")
    # Independent constitutive expression and reconstructed native targets.
    phase = np.where(
        T <= c.solidus_k,
        0.0,
        np.where(T >= c.liquidus_k, 1.0, (T - c.solidus_k) / (c.liquidus_k - c.solidus_k)),
    )
    expected_H = c.heat_capacity_j_kg_k * T + c.latent_heat_j_kg * phase
    if (
        not np.allclose(f, phase, rtol=0, atol=1e-10)
        or not np.allclose(H, expected_H, rtol=1e-12, atol=1e-5)
        or T.min() < min(c.initial_temperature_k, c.inlet_temperature_k, *c.coolants) - 1e-7
        or T.max() > max(c.initial_temperature_k, c.inlet_temperature_k) + 1e-7
        or not np.allclose(T[0], c.initial_temperature_k, rtol=0, atol=1e-10)
    ):
        raise ValueError("native enthalpy, phase or temperature audit failed")
    centers = [(a[:-1] + a[1:]) / 2 for a in (x, y, z)]
    expected_q = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1).reshape(-1, 3)
    expected_t = np.column_stack((T[-1].ravel(), f[-1].ravel()))
    if (
        not np.allclose(archived_q, expected_q, rtol=0, atol=1e-12)
        or not np.allclose(archived_t, expected_t, rtol=0, atol=1e-12)
        or not np.allclose(query, expected_q, rtol=1e-6, atol=1e-8)
        or not np.allclose(target, expected_t, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native casting target misaligned")
    # Independent scalar segment integration (not solver face_conductances).
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    walls = np.zeros((n, 3))
    zone_edges = c.length_m * np.array([0.0, c.mould_end_fraction, c.secondary_end_fraction, 1.0])
    for i, (film, tc) in enumerate(zip(c.film_coefficients, c.coolants, strict=True)):
        if film == 0:
            continue
        for transverse, dnormal, st in (
            (y, dx[0], sx0),
            (y, dx[-1], sx1),
            (x, dy[0], sy0),
            (x, dy[-1], sy1),
        ):
            # Analytical integral of parabolic normalized face profile.
            norm = transverse / transverse[-1]
            primitive = 3 * norm**2 - 2 * norm**3 - norm
            trans = 1 + c.transverse_film_variation * np.diff(primitive) / np.diff(norm)
            for j in range(c.nz):
                lo = max(z[j], zone_edges[i])
                hi = min(z[j + 1], zone_edges[i + 1])
                if hi <= lo:
                    continue
                a, b = (np.array([lo, hi]) - zone_edges[i]) / (zone_edges[i + 1] - zone_edges[i])
                h = film * trans * (1 + c.axial_film_variation * (1 - a - b))
                coeff = 1 / (1 / h + dnormal / (2 * c.conductivity_w_m_k))
                walls[:, i] += ((st[:, :, j] - tc) * coeff * np.diff(transverse) * (hi - lo)).sum(
                    axis=1
                )
    fl_in = float(
        c.heat_capacity_j_kg_k * c.inlet_temperature_k
        + c.latent_heat_j_kg
        * max(0.0, min(1.0, (c.inlet_temperature_k - c.solidus_k) / (c.liquidus_k - c.solidus_k)))
    )
    mdot = c.density_kg_m3 * c.speed_m_s * dx[:, None] * dy[None, :]
    adv = np.column_stack((np.full(n, mdot.sum() * fl_in), (mdot * eh).sum(axis=(1, 2))))
    if not np.allclose(walls, fw, rtol=1e-10, atol=1e-6) or not np.allclose(
        adv, aw, rtol=1e-10, atol=1e-6
    ):
        raise ValueError("native boundary powers do not reconstruct")
    cw = np.vstack((np.zeros(3), np.cumsum(walls * dt[:, None], axis=0)))[ids]
    ca = np.vstack((np.zeros(2), np.cumsum(adv * dt[:, None], axis=0)))[ids]
    if (
        not np.allclose(cw, claimed_wall, rtol=1e-10, atol=1e-4)
        or not np.allclose(ca[:, 0], claimed_in, rtol=1e-10, atol=1e-4)
        or not np.allclose(ca[:, 1], claimed_out, rtol=1e-10, atol=1e-4)
    ):
        raise ValueError("native cumulative boundary energy did not reconstruct")
    E = c.density_kg_m3 * (H * dx[:, None, None] * dy[None, :, None] * dz[None, None, :]).sum(
        axis=(1, 2, 3)
    )
    residual = E - E[0] - ca[:, 0] + ca[:, 1] + cw.sum(axis=1)
    denominator = np.maximum(1.0, abs(E[0]) + np.abs(ca).sum(axis=1) + np.abs(cw).sum(axis=1))
    return float(np.max(np.abs(residual / denominator)))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    problem = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Graded 3-D steel billet transient phase-change thermal transport",
        domain="civil metallurgical manufacturing",
        fields=FIELDS,
        field_scale=(1800.0, 1.0),
        characteristic_length_m=3.0,
        geometry_params={
            "width_m": (0.13, 0.20),
            "thickness_m": (0.10, 0.17),
            "length_m": (2.0, 3.0),
        },
        operating_params={
            "speed_m_s": (0.012, 0.025),
            "duration_s": (85.0, 140.0),
            "inlet_temperature_k": (1785.0, 1840.0),
            "mould_end_fraction": (0.20, 0.30),
            "secondary_end_fraction": (0.65, 0.80),
            "mould_film_w_m2_k": (650.0, 1050.0),
            "spray_film_w_m2_k": (180.0, 350.0),
            "downstream_film_w_m2_k": (20.0, 55.0),
            "transverse_film_variation": (0.2, 0.6),
            "axial_film_variation": (0.1, 0.45),
        },
        tolerance=0.10,
        reference={
            "name": "PINNeAPPle 3-D finite-volume enthalpy advection-conduction",
            "implements": "solver",
            "provenance": "Actual graded native 3-D cell averages, raw face histories and independent ledger; illustrative material and films",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        mesh, q, t = native_fields(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=mesh.points, normals=mesh.normals, query=q, target=t)

    return problem, simulate
