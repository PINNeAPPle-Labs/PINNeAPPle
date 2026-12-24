"""Native 1-D transient gas/liquid pipe and forward LPM adapter."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.transient_flow_assurance import (
    LIMITATIONS,
    FlowAssuranceConfig,
    pipe_coordinates,
    solve_flow_assurance,
)

CASE_NAME = "transient_gas_liquid_flowline"
FIELDS = {
    "pressure_pa": "Pa",
    "gas_volume_fraction": "fraction",
    "axial_velocity_m_s": "m/s",
    "sampled_peak_pressure_pa": "Pa",
}


def config_for(g, o):
    return FlowAssuranceConfig(**g, **o)


def surface_geometry(c, folder):
    """Swept faceted pipe envelope for real 1-D centerline; no 3-D CFD mesh."""
    stations, query = pipe_coordinates(c)
    tangent = np.diff(stations, axis=0) / c.dx_m
    tangent = np.vstack((tangent[0], 0.5 * (tangent[:-1] + tangent[1:]), tangent[-1]))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    n1 = np.broadcast_to(np.array([0.0, 1.0, 0.0]), tangent.shape)
    n2 = np.cross(tangent, n1)
    sectors = 16
    theta = 2 * np.pi * np.arange(sectors) / sectors
    radius = c.diameter_m / 2
    rings = stations[:, None, :] + radius * (
        np.cos(theta)[None, :, None] * n1[:, None, :]
        + np.sin(theta)[None, :, None] * n2[:, None, :]
    )
    verts = np.vstack((rings.reshape(-1, 3), stations[[0, -1]]))
    faces = []
    for k in range(c.cells):
        for j in range(sectors):
            jj = (j + 1) % sectors
            a, b = k * sectors + j, k * sectors + jj
            d, e = (k + 1) * sectors + j, (k + 1) * sectors + jj
            faces.extend(((a, b, e), (a, e, d)))
    last = c.cells * sectors
    for j in range(sectors):
        jj = (j + 1) % sectors
        faces.append((len(verts) - 2, jj, j))
        faces.append((len(verts) - 1, last + j, last + jj))
    faces = np.asarray(faces, dtype=int)
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    points = tri.mean(axis=1)
    np.savez_compressed(
        folder / "geometry.npz",
        vertices_m=verts,
        surface_triangles=faces,
        surface_points_m=points,
        surface_normals=normals,
        centerline_m=stations,
    )
    with (folder / "surface.obj").open("w") as f:
        f.write("# 1-D pipe centerline display envelope, not a 3-D FV mesh\n")
        for v in verts:
            f.write("v " + " ".join(map(str, v)) + "\n")
        for face in faces:
            f.write("f " + " ".join(map(str, face + 1)) + "\n")
    return points, normals, query


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_flow_assurance(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    points, normals, query = surface_geometry(c, folder)
    target = np.column_stack(
        (r.pressure_pa[-1], r.gas_fraction[-1], r.velocity_m_s[-1], r.pressure_pa.max(axis=0))
    )
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=r.time_s,
        state=r.state,
        pressure_pa=r.pressure_pa,
        gas_fraction=r.gas_fraction,
        velocity_m_s=r.velocity_m_s,
        sound_m_s=r.sound_m_s,
        step_time_s=r.step_time_s,
        step_boundary_flux=r.step_boundary_flux,
        step_gravity_impulse_ns=r.step_gravity_impulse_ns,
        step_friction_impulse_ns=r.step_friction_impulse_ns,
        step_friction_dissipation_j=r.step_friction_dissipation_j,
        cumulative_in=r.cumulative_in,
        cumulative_out=r.cumulative_out,
        cumulative_gravity_ns=r.cumulative_gravity_ns,
        cumulative_friction_ns=r.cumulative_friction_ns,
        relative_residual=r.relative_residual,
        lpm_query_m=query,
        lpm_target=target,
    )
    meta = {
        "solver": "PINNeAPPle 1-D conservative Rusanov isothermal barotropic gas-liquid",
        "solver_module": "pinneapple_simulation.oilfield.transient_flow_assurance",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "query_semantics": "Actual 1-D pipe cell centers in 3-D envelope; cross-section averaged fields. Peak pressure sampled at saved report times.",
        "limitations": LIMITATIONS,
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return points, normals, query, target


def audit_native(path, g, o, query, target):
    """Independent EOS, FV boundary/source recurrence and mass/momentum ledger replay."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    keys = (
        "time_s",
        "state",
        "pressure_pa",
        "gas_fraction",
        "velocity_m_s",
        "sound_m_s",
        "step_time_s",
        "step_boundary_flux",
        "step_gravity_impulse_ns",
        "step_friction_impulse_ns",
        "step_friction_dissipation_j",
        "cumulative_in",
        "cumulative_out",
        "cumulative_gravity_ns",
        "cumulative_friction_ns",
        "lpm_query_m",
        "lpm_target",
    )
    if any(k not in a or not np.isfinite(a[k]).all() for k in keys):
        raise ValueError("missing/nonfinite flowline native history")
    t, tt = a["time_s"], a["step_time_s"]
    n = len(tt) - 1
    state = a["state"]
    if (
        state.shape != (c.snapshots, c.cells, 3)
        or n < 1
        or np.any(np.diff(tt) <= 0)
        or tt[0] != 0.0
        or not np.isclose(tt[-1], c.duration_s, rtol=0, atol=1e-9)
        or not np.allclose(t, np.linspace(0, c.duration_s, c.snapshots), rtol=0, atol=1e-10)
        or a["step_boundary_flux"].shape != (n, 2, 3)
        or any(
            a[k].shape != (n,)
            for k in (
                "step_gravity_impulse_ns",
                "step_friction_impulse_ns",
                "step_friction_dissipation_j",
            )
        )
    ):
        raise ValueError("native time/field ledger shapes invalid")
    idx = np.searchsorted(tt, t - 1e-10)
    if not np.allclose(tt[idx], t, rtol=0, atol=1e-9):
        raise ValueError("native snapshots not actual step times")
    Al = 1 / c.liquid_sound_speed_m_s**2
    B = c.liquid_reference_density_kg_m3 - c.reference_pressure_pa * Al
    cg2 = c.gas_isothermal_speed_m_s**2

    def unpack(U):
        gas, liquid, mom = np.moveaxis(U, -1, 0)
        rho = gas + liquid
        if np.any(gas < 0) or np.any(liquid < 0) or np.any(rho <= 0):
            raise ValueError("native partial mass domain failed")
        b = B - liquid - Al * gas * cg2
        d = np.sqrt(b * b + 4 * Al * B * gas * cg2)
        # Same physical quadratic, independently evaluated with stable roots.
        den = d + b
        positive_root = np.divide(2 * B * gas * cg2, den, out=np.zeros_like(rho), where=den > 0)
        p = np.where(b >= 0, positive_root, (d - b) / (2 * Al))
        if p.min() < c.min_pressure_pa or p.max() > c.max_pressure_pa:
            raise ValueError("native EOS pressure domain failed")
        rg = p / cg2
        rl = B + Al * p
        volume_sum = gas / rg + liquid / rl
        frac = (gas / rg) / volume_sum
        u = mom / rho
        sound = np.sqrt(1 / (rho * (gas / (rg**2 * cg2) + liquid * Al / rl**2)))
        if not np.allclose(volume_sum, 1.0, rtol=1e-11, atol=1e-11):
            raise ValueError("native EOS volume closure failed")
        return p, frac, u, sound

    def pack(p, frac, v):
        mg = frac * p / cg2
        ml = (1 - frac) * (B + Al * p)
        return np.array((mg, ml, (mg + ml) * v))

    U = np.tile(
        pack(c.reference_pressure_pa, c.initial_gas_fraction, c.initial_velocity_m_s), (c.cells, 1)
    )
    if not np.allclose(state[0], U, rtol=1e-12, atol=1e-9):
        raise ValueError("native initial state mismatch")
    edges = np.linspace(0, c.length_m, c.cells + 1)
    overlap = np.maximum(0.0, np.minimum(edges[1:], c.length_m / 2) - edges[:-1])
    slopes = c.incline_sine * (2 * overlap / np.diff(edges) - 1)
    vol = c.area_m2 * c.dx_m
    snaps = {int(k): j for j, k in enumerate(idx)}
    dt = np.diff(tt)
    snapshots = [U.copy()]
    left_cum, right_cum = [np.zeros(3)], [np.zeros(3)]
    grav_cum, fric_cum = [0.0], [0.0]
    lin, rout = np.zeros(3), np.zeros(3)
    gs, fs = 0.0, 0.0
    for k, h in enumerate(dt):
        f = (tt[k] + tt[k + 1]) / (2 * c.duration_s)
        pin = (
            c.reference_pressure_pa
            + c.inlet_head_pa
            + (c.inlet_pulse_pa if 0.2 <= f < 0.5 else 0.0)
        )
        ain = c.initial_gas_fraction + (c.gas_fraction_pulse if 0.25 <= f < 0.5 else 0.0)
        pout = c.reference_pressure_pa + (c.outlet_pulse_pa if 0.55 <= f < 0.8 else 0.0)
        pp, aa, uu, _ = unpack(U)
        left = pack(pin, ain if uu[0] >= 0 else aa[0], uu[0])
        right = pack(pout, aa[-1] if uu[-1] >= 0 else c.initial_gas_fraction, uu[-1])
        ex = np.vstack((left, U, right))
        p, _, v, cs = unpack(ex)
        wave = np.maximum(np.abs(v[:-1]) + cs[:-1], np.abs(v[1:]) + cs[1:])
        if h * wave.max() / c.dx_m > c.cfl + 1e-9:
            raise ValueError("native Rusanov CFL violated")
        P = np.column_stack((ex[:, 0] * v, ex[:, 1] * v, ex[:, 2] * v + p))
        flux = (P[1:] + P[:-1] - wave[:, None] * (ex[1:] - ex[:-1])) / 2
        if not np.allclose(
            np.stack((flux[0], flux[-1])), a["step_boundary_flux"][k], rtol=1e-9, atol=1e-5
        ):
            raise ValueError("native boundary flux mismatch")
        U = U - h / c.dx_m * np.diff(flux, axis=0)
        density = U[:, :2].sum(axis=1)
        impulse = -h * density * 9.80665 * slopes
        U[:, 2] += impulse
        # Independently use velocity form of exact quadratic drag step.
        before = U[:, 2] / density
        after = before / (1 + h * c.darcy_friction * np.abs(before) / (2 * c.diameter_m))
        fric = density * (after - before)
        energy_loss = float(vol * np.sum(0.5 * density * (before**2 - after**2)))
        U[:, 2] = density * after
        gimp = float(vol * impulse.sum())
        fimp = float(vol * fric.sum())
        if (
            not np.isclose(gimp, a["step_gravity_impulse_ns"][k], rtol=1e-9, atol=1e-5)
            or not np.isclose(fimp, a["step_friction_impulse_ns"][k], rtol=1e-9, atol=1e-5)
            or not np.isclose(
                energy_loss, a["step_friction_dissipation_j"][k], rtol=1e-8, atol=1e-5
            )
        ):
            raise ValueError("native source impulse recurrence mismatch")
        lin += h * c.area_m2 * flux[0]
        rout += h * c.area_m2 * flux[-1]
        gs += gimp
        fs += fimp
        if k + 1 in snaps:
            j = snaps[k + 1]
            if not np.allclose(U, state[j], rtol=1e-9, atol=1e-5):
                raise ValueError("native FV snapshot recurrence mismatch")
            snapshots.append(U.copy())
            left_cum.append(lin.copy())
            right_cum.append(rout.copy())
            grav_cum.append(gs)
            fric_cum.append(fs)
    lin, rout, gs, fs = map(np.asarray, (left_cum, right_cum, grav_cum, fric_cum))
    for k, v in (
        ("cumulative_in", lin),
        ("cumulative_out", rout),
        ("cumulative_gravity_ns", gs),
        ("cumulative_friction_ns", fs),
    ):
        if not np.allclose(a[k], v, rtol=1e-9, atol=1e-4):
            raise ValueError("native cumulative flowline ledger mismatch")
    initial = state[0].sum(axis=0) * vol
    source = np.column_stack((t * 0.0, t * 0.0, gs + fs))
    total = state.sum(axis=1) * vol
    residual = (total - initial - lin + rout - source) / np.maximum(
        1.0, np.abs(initial) + np.abs(lin) + np.abs(rout) + np.abs(source)
    )
    p, frac, u, cs = unpack(state)
    for k, v in (
        ("pressure_pa", p),
        ("gas_fraction", frac),
        ("velocity_m_s", u),
        ("sound_m_s", cs),
    ):
        if not np.allclose(a[k], v, rtol=1e-9, atol=1e-6):
            raise ValueError("native primitive/EOS history mismatch")
    xyz = np.column_stack(
        (
            np.r_[0.0, np.cumsum(c.dx_m * np.sqrt(1 - slopes**2))],
            np.zeros(c.cells + 1),
            np.r_[0.0, np.cumsum(c.dx_m * slopes)],
        )
    )
    expected_q = 0.5 * (xyz[:-1] + xyz[1:])
    expected_t = np.column_stack((p[-1], frac[-1], u[-1], p.max(axis=0)))
    if (
        not np.allclose(a["lpm_query_m"], expected_q, rtol=0, atol=1e-10)
        or not np.allclose(a["lpm_target"], expected_t, rtol=1e-10, atol=1e-5)
        or not np.allclose(query, expected_q, rtol=1e-6, atol=1e-6)
        or not np.allclose(target, expected_t, rtol=1e-6, atol=1e-6)
    ):
        raise ValueError("native target alignment mismatch")
    return float(np.max(np.abs(residual)))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Transient isothermal gas-liquid flowline",
        domain="civil oil/gas flow assurance",
        fields=FIELDS,
        field_scale=(5e6, 1.0, 5.0, 5e6),
        characteristic_length_m=400.0,
        geometry_params={
            "length_m": (280.0, 360.0),
            "diameter_m": (0.15, 0.22),
            "incline_sine": (0.01, 0.025),
        },
        operating_params={
            "initial_gas_fraction": (0.24, 0.42),
            "inlet_head_pa": (25000.0, 45000.0),
            "inlet_pulse_pa": (15000.0, 35000.0),
            "gas_fraction_pulse": (0.05, 0.14),
            "outlet_pulse_pa": (18000.0, 35000.0),
            "darcy_friction": (0.018, 0.035),
            "duration_s": (42.0, 58.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle isothermal homogeneous gas/liquid compressible Rusanov FV",
            "implements": "solver",
            "provenance": "Two partial masses, EOS and independently reconstructed native boundary and source momentum ledgers.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        points, normals, q, t = native_fields(
            spec.geometry, spec.operating, Path(native_dir) / spec.label
        )
        return pp.lpm.case(spec, points=points, normals=normals, query=q, target=t)

    return p, simulate
