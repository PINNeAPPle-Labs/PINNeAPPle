"""Native 2D compressible layered compositional forecast and independent replay."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.compositional2d import (
    SCOPE,
    LayeredCompositionalConfig,
    solve_layered,
)
from pinneapple_simulation.oilfield.compositional_displacement import binary_flash

from .continuous_casting import brick_mesh

CASE_NAME = "layered_compositional_2d"
FIELDS = {
    "pressure_pa": "Pa",
    "temperature_k": "K",
    "co2_mole_fraction": "1",
    "vapor_mole_fraction": "1",
    "vapor_volume_fraction": "1",
    "liquid_co2_mole_fraction": "1",
    "vapor_co2_mole_fraction": "1",
    "total_molar_density_mol_m3": "mol/m3",
}


def config_for(g, o):
    return LayeredCompositionalConfig(**g, **o)


def mesh_for(c):
    return brick_mesh(
        (
            np.linspace(0, c.length_m, c.nx + 1),
            np.linspace(0, c.width_m, c.ny + 1),
            [0, c.thickness_m],
        )
    )


def target_for(c, p, T, n, a, b, sg, x, y):
    _, phi = c.rock()
    return np.column_stack(
        [
            p.ravel(),
            T.ravel(),
            (a / n).ravel(),
            b.ravel(),
            sg.ravel(),
            x.ravel(),
            y.ravel(),
            (n / (phi * c.volume)).ravel(),
        ]
    )


def archive_native(c, r, folder):
    m = mesh_for(c)
    m.export(folder)
    q = m.nodes[m.cells].mean(1)
    y = target_for(
        c,
        r.pressure_pa[-1],
        r.temperature_k[-1],
        r.total_moles[-1],
        r.co2_moles[-1],
        r.vapor_mole_fraction[-1],
        r.vapor_volume_fraction[-1],
        r.liquid_co2[-1],
        r.vapor_co2[-1],
    )
    perm, phi = c.rock()
    # Preserve every accepted state and boundary flux; independent replay
    # reconstructs all internal 2D face fluxes without storing duplicate arrays.
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=r.time_s,
        pressure_pa=r.pressure_pa,
        temperature_k=r.temperature_k,
        total_moles=r.total_moles,
        co2_moles=r.co2_moles,
        sensible_j=r.sensible_j,
        vapor_mole_fraction=r.vapor_mole_fraction,
        vapor_volume_fraction=r.vapor_volume_fraction,
        liquid_co2=r.liquid_co2,
        vapor_co2=r.vapor_co2,
        phase_volume_m3=r.phase_volume_m3,
        phase_boundary_flux_m3_s=r.phase_flux_x_m3_s[:, :, [0, -1], :],
        component_boundary_flux_mol_s=r.component_flux_x_mol_s[:, :, [0, -1], :],
        sensible_boundary_flux_w=r.sensible_flux_x_w[:, [0, -1], :],
        rock_heat_sum_w=r.rock_heat_w.sum((1, 2)),
        control_pressure_pa=r.control_pressure_pa,
        control_co2_fraction=r.control_co2_fraction,
        permeability_m2=perm,
        porosity=phi,
        query_m=q,
        target=y,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle actual conservative 2D binary compressible pressure-volume FV",
                "configuration": asdict(c),
                "diagnostics": r.diagnostics(c),
                "scope": SCOPE,
                "query": "Final-time forward forecast, actual 2D cell centres; constant physical third-direction thickness. Geometry and scheduled control supplied, no observation assimilation or field validation.",
                "phase_semantics": "Vapor mole fraction differs from vapor volume saturation; absent phase compositions are virtual normalized incipient phase. Local pressure is solved from component moles and fixed pore volume. Pressure-dependent illustrative volume laws, not cubic EOS.",
                "native_archive": "All accepted states and boundary rates stored. Independent audit reconstructs internal phase Darcy fluxes, component/heat steps and global ledgers from these histories.",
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
    return archive_native(c, solve_layered(c), folder)


def independent_flash(c, z, p, T):
    k1, k2 = c.k_values(p, T)
    b, x, y = binary_flash(z, k1, k2)
    vl, vv = c.volumes(p, T)
    vm = (1 - b) * vl + b * vv
    sg = b * vv / vm
    return b, x, y, vl, vv, sg, vm


def audit_config(path, c, q, target):
    """Independent vectorized 2D phase/volume and signed flux recurrence.

    The previous independently tested binary Rachford-Rice implementation is
    used here; no call to the new pressure inverter or new flux routine.
    """
    perm, phi = c.rock()
    pv = phi * c.volume
    C = c.rock_bulk_heat_capacity_j_m3k * c.volume
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        p = a["pressure_pa"]
        T = a["temperature_k"]
        n = a["total_moles"]
        co2 = a["co2_moles"]
        U = a["sensible_j"]
        b = a["vapor_mole_fraction"]
        sg = a["vapor_volume_fraction"]
        xl = a["liquid_co2"]
        yv = a["vapor_co2"]
        phase_v = a["phase_volume_m3"]
        pin = a["control_pressure_pa"]
        zin = a["control_co2_fraction"]
        fluxvol = a["phase_boundary_flux_m3_s"]
        fluxm = a["component_boundary_flux_mol_s"]
        fluxh = a["sensible_boundary_flux_w"]
        rocksum = a["rock_heat_sum_w"]
        nt = len(t) - 1
        shape = (len(t), c.nx, c.ny)
        if (
            t.ndim != 1
            or nt < 1
            or t[0] != 0
            or not np.isclose(t[-1], c.duration_s, rtol=1e-10)
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
            or np.max(np.diff(t)) > c.max_step_s * (1 + 1e-9)
            or any(
                v.shape != shape or not np.isfinite(v).all()
                for v in (p, T, n, co2, U, b, sg, xl, yv)
            )
            or n.min() <= 0
            or co2.min() < 0
            or np.any(co2 > n)
            or p.min() < 4e6
            or p.max() > 19e6
            or T.min() < 290
            or T.max() > 380
            or phase_v.shape != (len(t), 2, c.nx, c.ny)
            or not np.isfinite(phase_v).all()
            or np.min(phase_v) < 0
            or pin.shape != (nt,)
            or zin.shape != (nt,)
            or fluxvol.shape != (nt, 2, 2, c.ny)
            or fluxm.shape != fluxvol.shape
            or fluxh.shape != (nt, 2, c.ny)
            or rocksum.shape != (nt,)
            or not all(np.isfinite(v).all() for v in (pin, zin, fluxvol, fluxm, fluxh, rocksum))
            or not np.allclose(a["permeability_m2"], perm, rtol=1e-12, atol=0)
            or not np.allclose(a["porosity"], phi, rtol=1e-12, atol=0)
        ):
            raise ValueError("native 2D compressible history invalid")
        q0 = mesh_for(c).nodes[mesh_for(c).cells].mean(1)
        y0 = target_for(c, p[-1], T[-1], n[-1], co2[-1], b[-1], sg[-1], xl[-1], yv[-1])
        if not np.allclose(q, q0, rtol=1e-6, atol=1e-6) or not np.allclose(
            target, y0, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native layered compositional target reconstruction mismatch")
        if not np.allclose(T[0], c.initial_temperature_k) or not np.allclose(
            co2[0] / n[0], c.initial_co2_mole_fraction
        ):
            raise ValueError("initial composition/temperature mismatch")
        expected_p = c.inlet_pressure_pa - (np.arange(c.nx) + 0.5) / c.nx * (
            c.inlet_pressure_pa - c.outlet_pressure_pa
        )
        if not np.allclose(p[0], expected_p[:, None], rtol=1e-10):
            raise ValueError("initial pressure mismatch")
        event = c.duration_s * c.switch_fraction
        if not np.any(np.isclose(t, event, rtol=1e-12, atol=1e-8)):
            raise ValueError("missing pressure/composition control event")
        if not np.allclose(
            pin,
            np.where(
                t[:-1] < event - 1e-8,
                c.inlet_pressure_pa,
                c.inlet_pressure_pa * c.late_inlet_pressure_factor,
            ),
        ) or not np.allclose(
            zin,
            np.where(
                t[:-1] < event - 1e-8, c.injection_co2_mole_fraction, c.late_injection_co2_fraction
            ),
        ):
            raise ValueError("control history mismatch")
        z = co2 / n
        bb, xx, yy, vl, vv, ss, vm = independent_flash(c, z, p, T)
        phase = max(
            float(np.max(abs(bb - b))),
            float(np.max(abs(xx - xl))),
            float(np.max(abs(yy - yv))),
            float(np.max(abs(ss - sg))),
        )
        vcalc = np.stack([n * (1 - bb) * vl, n * bb * vv], axis=1)
        volume = float(max(np.max(abs(vcalc - phase_v) / pv), np.max(abs(vcalc.sum(1) - pv) / pv)))
        if (
            phase > 1e-9
            or volume > 1e-8
            or not np.allclose(
                U,
                (C + n * c.fluid_molar_cp_j_molk) * (T - c.heat_reference_k),
                rtol=1e-10,
                atol=1e-6,
            )
        ):
            raise ValueError("native phase/volume/sensible constitutive mismatch")
        comp = 0.0
        thermal = 0.0
        faceerr = 0.0
        # Chunked vectorized traversal of independent TPFA face rates.
        for i in range(0, nt, 256):
            sl = slice(i, min(nt, i + 256))
            j = sl.stop
            pp = p[sl]
            tt = T[sl]
            nn = n[sl]
            aa = co2[sl]
            liq_mobility = (1 - ss[sl]) ** 2 / c.liquid_viscosity_pa_s
            v = ss[sl] ** 2 / c.vapor_viscosity_pa_s
            values = (liq_mobility, v, xx[sl], yy[sl], vl[sl], vv[sl], tt)
            ux = np.zeros((j - i, 2, c.nx + 1, c.ny))
            uy = np.zeros((j - i, 2, c.nx, c.ny + 1))
            fx = np.zeros_like(ux)
            fy = np.zeros_like(uy)
            hx = np.zeros((j - i, c.nx + 1, c.ny))
            hy = np.zeros((j - i, c.nx, c.ny + 1))

            def side(trans, dp, up):
                ml, mv, x, y, vol_l, vol_v, temp = up
                ql = trans * dp * ml
                qv = trans * dp * mv
                nl = ql / vol_l
                nv = qv / vol_v
                total = nl + nv
                return (
                    np.stack([ql, qv], axis=1),
                    np.stack([total, nl * x + nv * y], axis=1),
                    total * c.fluid_molar_cp_j_molk * (temp - c.heat_reference_k),
                )

            for axis, uf, ff, hf in ((1, ux, fx, hx), (2, uy, fy, hy)):
                left = [slice(None)] * 3
                right = left.copy()
                left[axis] = slice(None, -1)
                right[axis] = slice(1, None)
                left = tuple(left)
                right = tuple(right)
                dp = pp[left] - pp[right]
                k = perm * (1 if axis == 1 else c.transverse_ratio)
                if axis == 1:
                    trans = c.dy * c.thickness_m / c.dx / (0.5 / k[:-1] + 0.5 / k[1:])
                else:
                    trans = c.dx * c.thickness_m / c.dy / (0.5 / k[:, :-1] + 0.5 / k[:, 1:])
                up = [np.where(dp >= 0, vv0[left], vv0[right]) for vv0 in values]
                qf, cf, h = side(trans, dp, up)
                if axis == 1:
                    uf[:, :, 1:-1] = qf
                    ff[:, :, 1:-1] = cf
                    hf[:, 1:-1] = h
                else:
                    uf[:, :, :, 1:-1] = qf
                    ff[:, :, :, 1:-1] = cf
                    hf[:, :, 1:-1] = h
            p_i = pin[sl, None]
            z_i = zin[sl, None]
            bi, xi, yi, vi_l, vi_v, si, _ = independent_flash(
                c, z_i, p_i, np.full_like(p_i, c.injection_temperature_k)
            )
            trans = 2 * perm[0] * c.dy * c.thickness_m / c.dx
            qb, fb, hb = side(
                trans,
                p_i - pp[:, 0],
                (
                    (1 - si) ** 2 / c.liquid_viscosity_pa_s,
                    si**2 / c.vapor_viscosity_pa_s,
                    xi,
                    yi,
                    vi_l,
                    vi_v,
                    np.full_like(p_i, c.injection_temperature_k),
                ),
            )
            ux[:, :, 0] = qb
            fx[:, :, 0] = fb
            hx[:, 0] = hb
            trans = 2 * perm[-1] * c.dy * c.thickness_m / c.dx
            qb, fb, hb = side(
                trans, pp[:, -1] - c.outlet_pressure_pa, [vv0[:, -1] for vv0 in values]
            )
            ux[:, :, -1] = qb
            fx[:, :, -1] = fb
            hx[:, -1] = hb
            rock = c.rock_exchange_w_m3k * c.volume * (c.rock_bath_k - tt)
            if np.min(ux[:, :, 0]) < -1e-12 or np.min(ux[:, :, -1]) < -1e-12:
                raise ValueError("unsupported reverse flow in archived control")
            for got, expected in (
                (fluxvol[sl], ux[:, :, [0, -1]]),
                (fluxm[sl], fx[:, :, [0, -1]]),
                (fluxh[sl], hx[:, [0, -1]]),
                (rocksum[sl], rock.sum((1, 2))),
            ):
                faceerr = max(
                    faceerr, float(np.max(abs(got - expected)) / max(np.max(abs(expected)), 1e-14))
                )
                if not np.allclose(got, expected, rtol=1e-8, atol=1e-10):
                    raise ValueError("native pressure-driven boundary flux mismatch")
            div = fx[:, :, :-1] - fx[:, :, 1:] + fy[:, :, :, :-1] - fy[:, :, :, 1:]
            dH = hx[:, :-1] - hx[:, 1:] + hy[:, :, :-1] - hy[:, :, 1:] + rock
            dt = np.diff(t)[sl, None, None]
            comp = max(
                comp,
                float(np.max(abs(n[i + 1 : j + 1] - nn - dt * div[:, 0]) / nn)),
                float(np.max(abs(co2[i + 1 : j + 1] - aa - dt * div[:, 1]) / nn)),
            )
            thermal = max(
                thermal,
                float(
                    np.max(abs(U[i + 1 : j + 1] - U[sl] - dt * dH)) / max(np.max(abs(U[sl])), 1.0)
                ),
            )
        if max(phase, volume, comp, thermal, faceerr) > 1e-8:
            raise ValueError("native independent recurrence failed")
        return tuple(float(x) for x in (phase, volume, comp, thermal, faceerr))


def audit_native(path, g, o, q, target):
    return audit_config(path, config_for(g, o), q, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Layered 2D compressible binary compositional forecast",
        domain="civil reservoir engineering",
        fields=FIELDS,
        field_scale=(1e7, 350.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e4),
        characteristic_length_m=24.0,
        geometry_params={
            "length_m": (22.0, 26.0),
            "width_m": (10.0, 14.0),
            "thickness_m": (2.7, 3.3),
            "porosity": (0.20, 0.24),
            "permeability_m2": (2.6e-14, 3.4e-14),
            "layer_contrast": (2.0, 3.0),
            "transverse_ratio": (0.28, 0.45),
        },
        operating_params={
            "inlet_pressure_pa": (12e6, 13e6),
            "outlet_pressure_pa": (8.3e6, 8.8e6),
            "injection_temperature_k": (315.0, 325.0),
            "injection_co2_mole_fraction": (0.80, 0.88),
            "duration_s": (300000.0, 420000.0),
            "switch_fraction": (0.48, 0.62),
            "late_injection_co2_fraction": (0.65, 0.75),
            "late_inlet_pressure_factor": (1.02, 1.06),
        },
        tolerance=0.20,
        reference={
            "name": "Native 2-D pressure-volume coupled conservative binary FV",
            "implements": "solver",
            "provenance": SCOPE,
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
