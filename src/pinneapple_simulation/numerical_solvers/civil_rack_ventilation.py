"""Civil contained rack-row ventilation: nonlinear porous resistance and heat.

Resolved 2-D plan cell topology, with effective Darcy–Forchheimer pressure
losses, steady incompressible air-volume balance and transient sensible heat.
This is a reduced ventilation network, NOT full Navier–Stokes or RANS CFD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized, spsolve


@dataclass(frozen=True)
class RackVentilation:
    cold_width_m: float = 1.2
    hot_width_m: float = 1.0
    rack_depth_m: float = 1.0
    rack_pitch_width_m: float = 0.65
    blank_gap_m: float = 0.12
    bypass_m: float = 0.10
    height_m: float = 2.0
    supply_m3_s: float = 4.5
    rack_power_w: float = 12000.0
    supply_temperature_k: float = 291.0
    air_density_kg_m3: float = 1.2
    cp_j_kgk: float = 1006.0
    rack_alpha_pa_s_m2: float = 30.0
    rack_beta_pa_s2_m3: float = 18.0
    aisle_alpha_pa_s_m2: float = 3.0
    aisle_beta_pa_s2_m3: float = 2.0
    conductivity_w_mk: float = 0.12
    heat_s: float = 40.0
    cool_s: float = 20.0
    resolution: int = 1
    heat_steps: int = 80
    cool_steps: int = 40
    uniform_control: bool = False

    def validate(self):
        positive = (
            self.cold_width_m,
            self.hot_width_m,
            self.rack_depth_m,
            self.rack_pitch_width_m,
            self.blank_gap_m,
            self.bypass_m,
            self.height_m,
            self.supply_m3_s,
            self.supply_temperature_k,
            self.air_density_kg_m3,
            self.cp_j_kgk,
            self.rack_alpha_pa_s_m2,
            self.aisle_alpha_pa_s_m2,
            self.heat_s,
            self.cool_s,
        )
        nonnegative = (
            self.rack_beta_pa_s2_m3,
            self.aisle_beta_pa_s2_m3,
            self.conductivity_w_mk,
            self.rack_power_w,
        )
        if (
            not np.isfinite((*positive, *nonnegative)).all()
            or min(positive) <= 0
            or min(nonnegative) < 0
            or self.resolution < 1
            or self.heat_steps < 1
            or self.cool_steps < 1
        ):
            raise ValueError("Unsupported civil rack-row ventilation configuration")


def grid(c):
    c.validate()
    m = c.resolution
    xb = np.array(
        [
            0,
            c.cold_width_m,
            c.cold_width_m + c.rack_depth_m,
            c.cold_width_m + c.rack_depth_m + c.hot_width_m,
        ]
    )
    yb = np.r_[
        0,
        np.cumsum(
            [
                c.bypass_m,
                c.rack_pitch_width_m,
                c.blank_gap_m,
                c.rack_pitch_width_m,
                c.blank_gap_m,
                c.rack_pitch_width_m,
                c.bypass_m,
            ]
        ),
    ]
    xe = np.concatenate(
        [np.linspace(xb[j], xb[j + 1], n * m + 1)[:-1] for j, n in enumerate((4, 3, 4))] + [xb[-1:]]
    )
    ye = np.concatenate(
        [np.linspace(yb[j], yb[j + 1], n * m + 1)[:-1] for j, n in enumerate((1, 3, 1, 3, 1, 3, 1))]
        + [yb[-1:]]
    )
    # Add exact inlet/outlet slot planes before assigning the cell regions.
    if not c.uniform_control:
        ye = np.sort(np.r_[ye, 0.45 * yb[-1], 0.55 * yb[-1]])
        ye = ye[np.r_[True, np.diff(ye) > 1e-12]]
    x = (xe[:-1] + xe[1:]) / 2
    y = (ye[:-1] + ye[1:]) / 2
    xx, yy = np.meshgrid(x, y, indexing="ij")
    rid = np.full(xx.shape, -1, int)
    if c.uniform_control:
        rid[:] = 0
    else:
        rid[xx < xb[1]] = 0
        rid[xx >= xb[2]] = 4
        middle = (xx >= xb[1]) & (xx < xb[2])
        for j in range(3):
            rid[middle & (yy >= yb[2 * j + 1]) & (yy < yb[2 * j + 2])] = j + 1
        rid[middle & ((yy < yb[1]) | (yy >= yb[-2]))] = 5
    active = rid >= 0
    ids = np.full(rid.shape, -1, int)
    ids[active] = np.arange(active.sum())
    dx, dy = np.meshgrid(np.diff(xe), np.diff(ye), indexing="ij")
    size = np.column_stack((dx[active], dy[active]))
    points = np.column_stack((xx[active], yy[active], np.full(active.sum(), c.height_m / 2)))
    return dict(
        x_edges_m=xe,
        y_edges_m=ye,
        region_grid=rid,
        cell_index=ids,
        points_m=points,
        cell_size_m=size,
        region_id=rid[active],
        volume_m3=size.prod(axis=1) * c.height_m,
    )


def topology(c, g):
    rid = g["region_id"]
    ids = g["cell_index"]
    size = g["cell_size_m"]
    points = g["points_m"]
    n = len(rid)
    # Isotropic aisle resistance, rack transverse through-flow with high
    # along-row resistance. These are illustrative effective coefficients,
    # not calibrated anisotropic permeability or fan curves.
    rack = (rid >= 1) & (rid <= 3)
    ax = np.where(rack, c.rack_alpha_pa_s_m2, c.aisle_alpha_pa_s_m2)
    bx = np.where(rack, c.rack_beta_pa_s2_m3, c.aisle_beta_pa_s2_m3)
    alpha = np.column_stack((ax, np.where(rack, 8 * ax, ax)))
    beta = np.column_stack((bx, np.where(rack, 8 * bx, bx)))
    pairs = []
    area = []
    axis = []
    al = []
    be = []
    conduct = []
    inc = []
    ina = []
    out = []
    outa = []
    outal = []
    outbe = []
    inlet_g = []
    wall_p = []
    wall_n = []
    for idx in np.argwhere(ids >= 0):
        p = ids[tuple(idx)]
        for a in range(2):
            fa = size[p, 1 - a] * c.height_m
            for sign in (-1, 1):
                near = idx.copy()
                near[a] += sign
                j = ids[tuple(near)] if np.all(near >= 0) and np.all(near < ids.shape) else -1
                half = size[p, a] / 2
                if j >= 0:
                    if sign < 0:
                        continue
                    pairs.append((p, j))
                    area.append(fa)
                    axis.append(a)
                    al.append(half * alpha[p, a] + size[j, a] / 2 * alpha[j, a])
                    be.append(half * beta[p, a] + size[j, a] / 2 * beta[j, a])
                    conduct.append(c.conductivity_w_mk * fa / (half + size[j, a] / 2))
                else:
                    inlet = (
                        a == 0
                        and sign == -1
                        and idx[0] == 0
                        and (c.uniform_control or points[p, 1] < 0.45 * g["y_edges_m"][-1])
                    )
                    outlet = (
                        a == 0
                        and sign == 1
                        and idx[0] == ids.shape[0] - 1
                        and (c.uniform_control or points[p, 1] > 0.55 * g["y_edges_m"][-1])
                    )
                    if inlet:
                        inc.append(p)
                        ina.append(fa)
                        inlet_g.append(c.conductivity_w_mk * fa / half)
                    elif outlet:
                        out.append(p)
                        outa.append(fa)
                        outal.append(half * alpha[p, a])
                        outbe.append(half * beta[p, a])
                    normal = np.zeros(3)
                    normal[a] = sign
                    wall_p.append(points[p] + normal * half)
                    wall_n.append(normal)
    e = np.array(pairs, int)
    farea = np.array(area)
    ax = np.array(axis, int)
    inc = np.array(inc, int)
    ina = np.array(ina)
    out = np.array(out, int)
    outa = np.array(outa)
    qi = c.supply_m3_s * ina / ina.sum()
    source = np.zeros(n)
    if c.uniform_control:
        source = 3 * c.rack_power_w * g["volume_m3"] / g["volume_m3"].sum()
    else:
        for j, m in enumerate((1.0, 0.9, 1.1), start=1):
            mask = rid == j
            source[mask] = m * c.rack_power_w * g["volume_m3"][mask] / g["volume_m3"][mask].sum()
    return dict(
        edge_cells=e,
        edge_area_m2=farea,
        edge_axis=ax,
        alpha_face=np.array(al),
        beta_face=np.array(be),
        thermal_edge_w_k=np.array(conduct),
        inlet_cells=inc,
        inlet_area_m2=ina,
        inlet_q_m3_s=qi,
        inlet_diffusion_w_k=np.array(inlet_g),
        outlet_cells=out,
        outlet_area_m2=outa,
        outlet_alpha=np.array(outal),
        outlet_beta=np.array(outbe),
        source_w=source,
        boundary_points_m=np.array(wall_p),
        boundary_normals=np.array(wall_n),
    )


def law(dp, a, b, area):
    # Stable inverse of dP=a*u+b*u*abs(u), including b=0.
    u = 2 * dp / (a + np.sqrt(a * a + 4 * b * abs(dp)))
    return u * area, area / (a + 2 * b * abs(u))


def fluxes(p, m):
    e = m["edge_cells"]
    out = m["outlet_cells"]
    q, d = law(p[e[:, 0]] - p[e[:, 1]], m["alpha_face"], m["beta_face"], m["edge_area_m2"])
    qo, do = law(p[out], m["outlet_alpha"], m["outlet_beta"], m["outlet_area_m2"])
    return q, d, qo, do


def residual(p, m):
    q, d, qo, do = fluxes(p, m)
    e = m["edge_cells"]
    n = len(p)
    out = m["outlet_cells"]
    r = np.bincount(e[:, 0], weights=q, minlength=n) - np.bincount(e[:, 1], weights=q, minlength=n)
    r += np.bincount(out, weights=qo, minlength=n) - np.bincount(
        m["inlet_cells"], weights=m["inlet_q_m3_s"], minlength=n
    )
    diag = np.bincount(e.ravel(), weights=np.repeat(d, 2), minlength=n) + np.bincount(
        out, weights=do, minlength=n
    )
    jac = coo_matrix(
        (
            np.r_[diag, -d, -d],
            (np.r_[np.arange(n), e[:, 0], e[:, 1]], np.r_[np.arange(n), e[:, 1], e[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    return r, jac


def pressure(c, g, m):
    n = len(g["points_m"])
    p = np.zeros(n)
    for _k in range(80):
        r, j = residual(p, m)
        norm = np.max(abs(r))
        if norm < c.supply_m3_s * 1e-11:
            break
        step = spsolve(j, -r)
        damp = 1.0
        for _ in range(25):
            candidate = p + damp * step
            if np.isfinite(candidate).all() and np.max(abs(residual(candidate, m)[0])) < norm:
                p = candidate
                break
            damp *= 0.5
        else:
            raise ValueError("Nonlinear rack resistance line search failed")
    else:
        raise ValueError("Nonlinear rack resistance did not converge")
    q, _, qo, _ = fluxes(p, m)
    if np.any(qo < -1e-10):
        raise ValueError("Return backflow outside thermal BC scope")
    return p, q, qo, _k


def velocities(g, m, q, qo):
    # Area-weighted face-normal velocities at cell center. All solid-wall
    # normal fluxes are zero. Exact conservation checks use face flows instead.
    n = len(g["points_m"])
    size = g["cell_size_m"]
    vol = g["volume_m3"]
    uv = np.zeros((n, 2))
    e = m["edge_cells"]
    for k, a in enumerate(m["edge_axis"]):
        uv[e[k, 0], a] += q[k]
        uv[e[k, 1], a] += q[k]
    np.add.at(uv[:, 0], m["inlet_cells"], m["inlet_q_m3_s"])
    np.add.at(uv[:, 0], m["outlet_cells"], qo)
    uv /= 2 * vol[:, None] / size
    return uv


def thermal(c, g, m, q, qo):
    n = len(g["points_m"])
    e = m["edge_cells"]
    rho_cp = c.air_density_kg_m3 * c.cp_j_kgk
    cap = g["volume_m3"] * rho_cp
    gd = m["thermal_edge_w_k"]
    adv = q * rho_cp
    # Face-oriented outward heat term: F=adv*T_upwind+G*(Tleft-Tright).
    a = gd + np.maximum(adv, 0)
    b = gd + np.maximum(-adv, 0)
    diag = np.bincount(e[:, 0], weights=a, minlength=n) + np.bincount(
        e[:, 1], weights=b, minlength=n
    )
    diag += np.bincount(m["outlet_cells"], weights=qo * rho_cp, minlength=n)
    diag += np.bincount(m["inlet_cells"], weights=m["inlet_diffusion_w_k"], minlength=n)
    mat = coo_matrix(
        (
            np.r_[diag, -b, -a],
            (np.r_[np.arange(n), e[:, 0], e[:, 1]], np.r_[np.arange(n), e[:, 1], e[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    return cap, mat


def solve(c):
    g = grid(c)
    m = topology(c, g)
    p, q, qo, it = pressure(c, g, m)
    uv = velocities(g, m, q, qo)
    cap, mat = thermal(c, g, m, q, qo)
    temp = np.zeros(len(p))
    hist = [temp]
    time = [0.0]
    activity = []
    for duration, steps, active in ((c.heat_s, c.heat_steps, 1.0), (c.cool_s, c.cool_steps, 0.0)):
        dt = duration / steps
        fac = factorized((mat + diags(cap / dt)).tocsc())
        for _ in range(steps):
            temp = fac(cap / dt * temp + active * m["source_w"])
            if not np.isfinite(temp).all():
                raise ValueError("Nonfinite thermal state")
            hist.append(temp)
            time.append(time[-1] + dt)
            activity.append(active)
    return {
        **g,
        **m,
        "pressure_pa": p,
        "edge_q_m3_s": q,
        "outlet_q_m3_s": qo,
        "velocity_m_s": uv,
        "capacity_j_k": cap,
        "temperature_rise_k": np.array(hist),
        "time_s": np.array(time),
        "load_fraction": np.array(activity),
        "newton_iterations": np.array(it),
    }


def audit(c, r):
    g = grid(c)
    m = topology(c, g)
    for k, v in {**g, **m}.items():
        if not np.array_equal(v, r[k]):
            raise ValueError(f"Native geometry or topology mismatch: {k}")
    p = r["pressure_pa"]
    q = r["edge_q_m3_s"]
    qo = r["outlet_q_m3_s"]
    e = m["edge_cells"]
    if not np.isfinite(p).all() or p.shape != (len(g["points_m"]),):
        raise ValueError("Invalid pressure")
    q2, _, qo2, _ = fluxes(p, m)
    if (
        not np.allclose(q, q2, rtol=1e-12, atol=1e-12)
        or not np.allclose(qo, qo2, rtol=1e-12, atol=1e-12)
        or not np.allclose(r["velocity_m_s"], velocities(g, m, q, qo), rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("Native hydraulic field mismatch")
    mass = np.zeros(len(p))
    np.add.at(mass, e[:, 0], q)
    np.add.at(mass, e[:, 1], -q)
    np.add.at(mass, m["outlet_cells"], qo)
    np.add.at(mass, m["inlet_cells"], -m["inlet_q_m3_s"])
    # Independent nonlinear pressure law in dimensional face velocities.
    v = q / m["edge_area_m2"]
    vo = qo / m["outlet_area_m2"]
    loss = m["alpha_face"] * v + m["beta_face"] * v * abs(v)
    oloss = m["outlet_alpha"] * vo + m["outlet_beta"] * vo * abs(vo)
    work = float(m["inlet_q_m3_s"] @ p[m["inlet_cells"]])
    diss = float(q @ loss + qo @ oloss)
    press_scale = max(abs(p).max(), 1.0)
    thermal_rise = r["temperature_rise_k"]
    dt = np.diff(r["time_s"])
    active = r["load_fraction"]
    dt0 = np.r_[
        np.full(c.heat_steps, c.heat_s / c.heat_steps),
        np.full(c.cool_steps, c.cool_s / c.cool_steps),
    ]
    act0 = np.r_[np.ones(c.heat_steps), np.zeros(c.cool_steps)]
    cap = g["volume_m3"] * c.air_density_kg_m3 * c.cp_j_kgk
    if (
        thermal_rise.shape != (len(dt0) + 1, len(p))
        or not np.isfinite(thermal_rise).all()
        or not np.array_equal(thermal_rise[0], np.zeros(len(p)))
        or r["time_s"][0] != 0
        or not np.allclose(dt, dt0, rtol=1e-12, atol=1e-12)
        or not np.array_equal(active, act0)
        or not np.allclose(cap, r["capacity_j_k"], rtol=1e-14, atol=0.0)
    ):
        raise ValueError("Invalid thermal history")
    z = thermal_rise[1:]
    rho_cp = c.air_density_kg_m3 * c.cp_j_kgk
    f = q * rho_cp * np.where(q >= 0, z[:, e[:, 0]], z[:, e[:, 1]]) + m["thermal_edge_w_k"] * (
        z[:, e[:, 0]] - z[:, e[:, 1]]
    )
    outlet = z[:, m["outlet_cells"]] * qo * rho_cp
    inlet_loss = z[:, m["inlet_cells"]] * m["inlet_diffusion_w_k"]
    local = np.diff(thermal_rise, axis=0) * cap / dt[:, None] - active[:, None] * m["source_w"]
    for j, (a, b) in enumerate(e):
        local[:, a] += f[:, j]
        local[:, b] -= f[:, j]
    for j, a in enumerate(m["outlet_cells"]):
        local[:, a] += outlet[:, j]
    for j, a in enumerate(m["inlet_cells"]):
        local[:, a] += inlet_loss[:, j]
    stored = thermal_rise @ cap
    in_w = active * m["source_w"].sum()
    loss_w = outlet.sum(axis=1) + inlet_loss.sum(axis=1)
    input_j = float(in_w @ dt)
    heat_loss = float(loss_w @ dt)
    # Exact rack/aisle/bypass rectangular volume accounting; blanks excluded.
    room_length = g["y_edges_m"][-1]
    if c.uniform_control:
        expected = (c.cold_width_m + c.hot_width_m + c.rack_depth_m) * room_length * c.height_m
    else:
        expected = (
            (c.cold_width_m + c.hot_width_m) * room_length
            + c.rack_depth_m * (3 * c.rack_pitch_width_m + 2 * c.bypass_m)
        ) * c.height_m
    # Rack-bank section flux per discrete porous branch.
    rack_q = []
    for j in (1, 2, 3, 5):
        mask = (g["region_id"][e[:, 0]] == 0) & (g["region_id"][e[:, 1]] == j)
        rack_q.append(float(q[mask].sum()))
    return {
        "mass_relative": float(np.max(abs(mass)) / c.supply_m3_s),
        "global_flow_relative": float(abs(qo.sum() - c.supply_m3_s) / c.supply_m3_s),
        "pressure_law_relative": float(
            max(
                np.max(abs(p[e[:, 0]] - p[e[:, 1]] - loss)),
                np.max(abs(p[m["outlet_cells"]] - oloss)),
            )
            / press_scale
        ),
        "work_relative": float(abs(work - diss) / max(abs(work), 1.0)),
        "pressure_work_w": work,
        "pressure_drop_max_pa": float(p.max()),
        "thermal_local_relative": float(np.max(abs(local)) / max(m["source_w"].sum(), 1.0)),
        "thermal_energy_relative": float(abs(stored[-1] + heat_loss - input_j) / max(input_j, 1.0)),
        "thermal_step_relative": float(
            np.max(abs(np.diff(stored) + dt * (loss_w - in_w))) / max(input_j, 1.0)
        ),
        "input_j": input_j,
        "heat_loss_j": heat_loss,
        "stored_end_j": float(stored[-1]),
        "temperature_peak_rise_k": float(thermal_rise.max()),
        "temperature_end_peak_rise_k": float(thermal_rise[-1].max()),
        "temperature_negative_rise": float(max(0.0, -thermal_rise.min())),
        "volume_relative": float(abs(g["volume_m3"].sum() - expected) / expected),
        "rack1_supply_m3_s": rack_q[0],
        "rack2_supply_m3_s": rack_q[1],
        "rack3_supply_m3_s": rack_q[2],
        "bypass_supply_m3_s": rack_q[3],
        "cells": int(len(p)),
        "steps": int(len(dt)),
    }


def uniform_limit(c):
    """Independent uniform 1-D pressure drop and plug-flow heating control."""
    if not c.uniform_control or c.conductivity_w_mk != 0:
        raise ValueError("Uniform advection-only control required")
    g = grid(c)
    m = topology(c, g)
    p, q, qo, _ = pressure(c, g, m)
    length = g["x_edges_m"][-1]
    area = c.height_m * g["y_edges_m"][-1]
    u = c.supply_m3_s / area
    exact = (c.aisle_alpha_pa_s_m2 * u + c.aisle_beta_pa_s2_m3 * u * u) * (
        length - g["points_m"][:, 0]
    )
    cap, mat = thermal(c, g, m, q, qo)
    rise = spsolve(mat, m["source_w"])
    out = float(qo @ rise[m["outlet_cells"]] / qo.sum())
    expected = m["source_w"].sum() / (c.air_density_kg_m3 * c.cp_j_kgk * c.supply_m3_s)
    return {
        "pressure_relative_l2": float(np.linalg.norm(p - exact) / np.linalg.norm(exact)),
        "outlet_rise_k": out,
        "analytical_outlet_rise_k": float(expected),
        "outlet_relative": float(abs(out - expected) / max(expected, 1e-12)),
    }
