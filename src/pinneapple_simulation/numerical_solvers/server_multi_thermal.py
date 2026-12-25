"""Civil 1U server board/chassis/component and finite-air-channel thermal FV.

Finite footprints, component sheets, board and chassis plates, mount/gap
contact paths and prescribed parallel lane volume flow with warming.
Not resolved fan/turbulence or a product thermal rating.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized, spsolve

# component id, class (CPU 0 / GPU 1 / memory 2), normalized footprint bounds
FOOTPRINTS = (
    (1, 0, 0.15, 0.29, 0.16, 0.35),
    (2, 0, 0.15, 0.29, 0.59, 0.78),
    (3, 1, 0.55, 0.79, 0.14, 0.44),
    (4, 1, 0.55, 0.79, 0.57, 0.87),
    (5, 2, 0.32, 0.37, 0.10, 0.35),
    (6, 2, 0.41, 0.46, 0.10, 0.35),
    (7, 2, 0.32, 0.37, 0.60, 0.85),
    (8, 2, 0.41, 0.46, 0.60, 0.85),
)
MOUNTS = (
    (0.05, 0.09, 0.05, 0.09),
    (0.91, 0.95, 0.05, 0.09),
    (0.05, 0.09, 0.91, 0.95),
    (0.91, 0.95, 0.91, 0.95),
)


@dataclass(frozen=True)
class ServerMultiThermal:
    length_m: float = 0.60
    width_m: float = 0.45
    board_thickness_m: float = 0.0016
    chassis_thickness_m: float = 0.002
    board_gap_m: float = 0.003
    air_height_m: float = 0.032
    cpu_thickness_m: float = 0.008
    gpu_thickness_m: float = 0.009
    ram_thickness_m: float = 0.005
    board_k_x: float = 15.0
    board_k_y: float = 8.0
    board_k_z: float = 0.55
    board_rhocp: float = 1.85e6
    chassis_k: float = 160.0
    chassis_rhocp: float = 2.43e6
    contact_m2k_w: float = 1e-4
    mount_m2k_w: float = 0.004
    gap_h: float = 3.0
    external_h: float = 6.0
    component_h: float = 100.0
    board_h: float = 20.0
    air_k: float = 0.16
    air_density: float = 1.2
    air_cp: float = 1006.0
    supply_m3_s: float = 0.065
    flow_skew: float = 0.20
    cpu_w: float = 250.0
    gpu_w: float = 400.0
    ram_w: float = 40.0
    ambient_k: float = 295.0
    stage1_s: float = 15.0
    stage2_s: float = 30.0
    cooldown_s: float = 15.0
    refinement: int = 1
    stage1_steps: int = 30
    stage2_steps: int = 60
    cooldown_steps: int = 30
    control: str = "server"

    def validate(self):
        positive = (
            self.length_m,
            self.width_m,
            self.board_thickness_m,
            self.chassis_thickness_m,
            self.board_gap_m,
            self.air_height_m,
            self.cpu_thickness_m,
            self.gpu_thickness_m,
            self.ram_thickness_m,
            self.board_k_x,
            self.board_k_y,
            self.board_k_z,
            self.board_rhocp,
            self.chassis_k,
            self.chassis_rhocp,
            self.mount_m2k_w,
            self.air_density,
            self.air_cp,
            self.supply_m3_s,
            self.ambient_k,
            self.stage1_s,
            self.stage2_s,
            self.cooldown_s,
        )
        nonnegative = (
            self.contact_m2k_w,
            self.gap_h,
            self.external_h,
            self.component_h,
            self.board_h,
            self.air_k,
            self.cpu_w,
            self.gpu_w,
            self.ram_w,
        )
        if (
            not np.isfinite((*positive, *nonnegative, self.flow_skew)).all()
            or min(positive) <= 0
            or min(nonnegative) < 0
            or max(self.cpu_thickness_m, self.gpu_thickness_m, self.ram_thickness_m)
            >= self.air_height_m
            or abs(self.flow_skew) >= 0.8
            or self.refinement < 1
            or min(self.stage1_steps, self.stage2_steps, self.cooldown_steps) < 1
            or self.control not in ("server", "rc", "plug")
        ):
            raise ValueError("Unsupported finite server thermal configuration")


def edges(a, n, length):
    a = sorted(set(a))
    return length * np.concatenate(
        [np.linspace(lo, hi, n + 1)[:-1] for lo, hi in zip(a[:-1], a[1:], strict=True)]
        + [np.array([a[-1]])]
    )


def grid(c):
    c.validate()
    xb = [0.0, 1.0]
    yb = [0.0, 1.0]
    if c.control == "server":
        for _, _, a, b, d, e in FOOTPRINTS:
            xb.extend((a, b))
            yb.extend((d, e))
        for a, b, d, e in MOUNTS:
            xb.extend((a, b))
            yb.extend((d, e))
    else:
        xb = [0.0, 0.25, 0.5, 0.75, 1.0]
        yb = [0.0, 1 / 3, 2 / 3, 1.0]
    xe = edges(xb, c.refinement, c.length_m)
    ye = edges(yb, c.refinement, c.width_m)
    x = (xe[:-1] + xe[1:]) / 2
    y = (ye[:-1] + ye[1:]) / 2
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dx, dy = np.meshgrid(np.diff(xe), np.diff(ye), indexing="ij")
    cid = np.zeros(xx.shape, int)
    typ = np.full(xx.shape, -1, int)
    mount = np.zeros(xx.shape, bool)
    if c.control == "server":
        for num, k, a, b, d, e in FOOTPRINTS:
            mask = (
                (xx >= a * c.length_m)
                & (xx < b * c.length_m)
                & (yy >= d * c.width_m)
                & (yy < e * c.width_m)
            )
            cid[mask] = num
            typ[mask] = k
        for a, b, d, e in MOUNTS:
            mount |= (
                (xx >= a * c.length_m)
                & (xx < b * c.length_m)
                & (yy >= d * c.width_m)
                & (yy < e * c.width_m)
            )
    ct = np.zeros(xx.shape)
    for k, t in enumerate((c.cpu_thickness_m, c.gpu_thickness_m, c.ram_thickness_m)):
        ct[typ == k] = t
    board_bottom = c.chassis_thickness_m + c.board_gap_m
    board_top = board_bottom + c.board_thickness_m
    th = np.stack(
        (
            np.full(xx.shape, c.chassis_thickness_m),
            np.full(xx.shape, c.board_thickness_m),
            ct,
            c.air_height_m - ct,
        )
    )
    zz = np.stack(
        (
            np.full(xx.shape, c.chassis_thickness_m / 2),
            np.full(xx.shape, board_bottom + c.board_thickness_m / 2),
            board_top + ct / 2,
            board_top + ct + (c.air_height_m - ct) / 2,
        )
    )
    ids = np.full(th.shape, -1, int)
    active = th > 0
    ids[active] = np.arange(active.sum())
    layer = np.broadcast_to(np.arange(4)[:, None, None], th.shape)[active]
    points = np.column_stack(
        (np.broadcast_to(xx, th.shape)[active], np.broadcast_to(yy, th.shape)[active], zz[active])
    )
    size = np.column_stack(
        (np.broadcast_to(dx, th.shape)[active], np.broadcast_to(dy, th.shape)[active], th[active])
    )
    comp = np.where(layer == 2, np.broadcast_to(cid, th.shape)[active], 0)
    return dict(
        x_edges_m=xe,
        y_edges_m=ye,
        layer_index=ids,
        cell_size_m=size,
        points_m=points,
        layer_id=layer,
        component_id=comp,
        component_grid=cid,
        component_type_grid=typ,
        mount_grid=mount,
        volume_m3=size.prod(axis=1),
    )


def topology(c, g):
    ids = g["layer_index"]
    size = g["cell_size_m"]
    layer = g["layer_id"]
    comp = g["component_id"]
    n = len(layer)
    typ = g["component_type_grid"]
    cid = g["component_grid"]
    vol = g["volume_m3"]
    # Effective component sheets (not resolved die/TIM/heatsink fins).
    ck = np.array([120.0, 100.0, 8.0])
    cc = np.array([2.30e6, 2.30e6, 1.80e6])
    enhancement = np.array([8.0, 7.0, 1.0])
    rho_cp = c.air_density * c.air_cp
    cap = np.empty(n)
    cap[layer == 0] = vol[layer == 0] * c.chassis_rhocp
    cap[layer == 1] = vol[layer == 1] * c.board_rhocp
    cap[layer == 3] = vol[layer == 3] * rho_cp
    for num, k, *_ in FOOTPRINTS:
        cap[comp == num] = vol[comp == num] * cc[k]
    ep = []
    gv = []
    kind = []
    advp = []
    advq = []
    out = []
    outq = []
    inlet = []
    inq = []
    inletg = []
    exterior = []
    exg = []
    source = np.zeros((n, 3))

    def connect(p, q, G, k):
        if G > 0:
            ep.append((p, q))
            gv.append(G)
            kind.append(k)

    nx, ny = cid.shape
    widths = np.diff(g["y_edges_m"])
    yc = (g["y_edges_m"][:-1] + g["y_edges_m"][1:]) / 2
    flowweights = widths * (1 + c.flow_skew * np.cos(2 * np.pi * (yc / c.width_m - 0.25)))
    if c.control != "server":
        flowweights = widths
    lane_q = c.supply_m3_s * flowweights / flowweights.sum()
    for j in range(ny):
        for i in range(nx):
            ch, board, component, air = ids[:, i, j]
            a = size[board, 0] * size[board, 1]
            for layer_idx, p in enumerate((ch, board, component, air)):
                if p < 0:
                    continue
                for axis in range(2):
                    ii = i + int(axis == 0)
                    jj = j + int(axis == 1)
                    if ii >= nx or jj >= ny:
                        continue
                    q = ids[layer_idx, ii, jj]
                    if q < 0:
                        continue
                    if layer_idx == 2 and cid[i, j] != cid[ii, jj]:
                        continue
                    if layer_idx == 0:
                        k = c.chassis_k
                    elif layer_idx == 1:
                        k = c.board_k_x if axis == 0 else c.board_k_y
                    elif layer_idx == 2:
                        k = ck[typ[i, j]]
                    else:
                        k = c.air_k if c.control == "server" else 0.0
                    face = size[p, 1 - axis] * min(size[p, 2], size[q, 2])
                    conduct = k * face / ((size[p, axis] + size[q, axis]) / 2)
                    connect(p, q, conduct, layer_idx)
            if c.control == "server":
                gc = a / c.mount_m2k_w if g["mount_grid"][i, j] else c.gap_h * a
                connect(ch, board, gc, 4)
                if component >= 0:
                    contact = (
                        c.contact_m2k_w
                        + size[board, 2] / (2 * c.board_k_z)
                        + size[component, 2] / (2 * ck[typ[i, j]])
                    )
                    connect(board, component, a / contact, 5)
                    h = c.component_h * enhancement[typ[i, j]]
                    connect(
                        component,
                        air,
                        a / (1 / h + size[component, 2] / (2 * ck[typ[i, j]])) if h > 0 else 0.0,
                        6,
                    )
                else:
                    connect(board, air, c.board_h * a, 7)
                exterior.append(ch)
                exg.append(c.external_h * a)
            elif c.control == "rc":
                connect(ch, board, c.gap_h * a, 4)
            if c.control != "rc":
                if i < nx - 1:
                    advp.append((air, ids[3, i + 1, j]))
                    advq.append(lane_q[j])
                if i == 0:
                    inlet.append(air)
                    inq.append(lane_q[j])
                    inletg.append(
                        c.air_k * size[air, 1] * size[air, 2] / (size[air, 0] / 2)
                        if c.control == "server"
                        else 0.0
                    )
                if i == nx - 1:
                    out.append(air)
                    outq.append(lane_q[j])
    if c.control == "server":
        for k, load in enumerate((c.cpu_w, c.gpu_w, c.ram_w)):
            for num, klass, *_ in FOOTPRINTS:
                if klass != k:
                    continue
                mask = comp == num
                count = sum(a[1] == k for a in FOOTPRINTS)
                source[mask, k] = load / count * vol[mask] / vol[mask].sum()
    else:
        mask = layer == (1 if c.control == "rc" else 3)
        source[mask, 0] = c.cpu_w * vol[mask] / vol[mask].sum()
    ep = np.asarray(ep, int).reshape(-1, 2)
    gv = np.array(gv)
    advp = np.asarray(advp, int).reshape(-1, 2)
    advq = np.array(advq)
    return dict(
        conduct_cells=ep,
        conductance_w_k=gv,
        conduct_kind=np.array(kind, int),
        advection_cells=advp,
        advection_q_m3_s=advq,
        outlet_cells=np.array(out, int),
        outlet_q_m3_s=np.array(outq),
        inlet_cells=np.array(inlet, int),
        inlet_q_m3_s=np.array(inq),
        inlet_diffusion_w_k=np.array(inletg),
        ambient_cells=np.array(exterior, int),
        ambient_conductance_w_k=np.array(exg),
        source_w=source,
        capacity_j_k=cap,
        lane_q_m3_s=lane_q,
    )


def matrix(c, g, m):
    n = len(g["layer_id"])
    e = m["conduct_cells"]
    a = m["advection_cells"]
    G = m["conductance_w_k"]
    aq = m["advection_q_m3_s"] * c.air_density * c.air_cp
    diag = np.bincount(e.ravel(), weights=np.repeat(G, 2), minlength=n)
    diag += np.bincount(a[:, 0], weights=aq, minlength=n)
    diag += np.bincount(
        m["outlet_cells"], weights=m["outlet_q_m3_s"] * c.air_density * c.air_cp, minlength=n
    )
    diag += np.bincount(m["inlet_cells"], weights=m["inlet_diffusion_w_k"], minlength=n)
    diag += np.bincount(m["ambient_cells"], weights=m["ambient_conductance_w_k"], minlength=n)
    return coo_matrix(
        (
            np.r_[diag, -G, -G, -aq],
            (
                np.r_[np.arange(n), e[:, 0], e[:, 1], a[:, 1]],
                np.r_[np.arange(n), e[:, 1], e[:, 0], a[:, 0]],
            ),
        ),
        shape=(n, n),
    ).tocsr()


def schedule(c):
    loads = (
        ((1.0, 0.25, 1.0), (0.45, 1.0, 1.0), (0.0, 0.0, 0.0))
        if c.control == "server"
        else ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    )
    return [
        (d, n, np.array(load))
        for d, n, load in zip(
            (c.stage1_s, c.stage2_s, c.cooldown_s),
            (c.stage1_steps, c.stage2_steps, c.cooldown_steps),
            loads,
            strict=True,
        )
    ]


def solve(c):
    g = grid(c)
    m = topology(c, g)
    mat = matrix(c, g, m)
    cap = m["capacity_j_k"]
    rise = np.zeros(len(cap))
    hist = [rise]
    time = [0.0]
    loads = []
    for duration, steps, load in schedule(c):
        dt = duration / steps
        integrate = factorized((mat + diags(cap / dt)).tocsc())
        for _ in range(steps):
            rise = integrate(cap / dt * rise + m["source_w"] @ load)
            if not np.isfinite(rise).all():
                raise ValueError("Nonfinite server thermal state")
            hist.append(rise)
            time.append(time[-1] + dt)
            loads.append(load)
    return {
        **g,
        **m,
        "temperature_rise_k": np.array(hist),
        "time_s": np.array(time),
        "load_fraction": np.array(loads),
    }


def audit(c, r):
    g = grid(c)
    m = topology(c, g)
    for k, v in {**g, **m}.items():
        if not np.array_equal(v, r[k]):
            raise ValueError(f"Native server topology/capacity mismatch: {k}")
    z = r["temperature_rise_k"]
    dt = np.diff(r["time_s"])
    load = r["load_fraction"]
    dt0 = np.concatenate([np.full(n, d / n) for d, n, _ in schedule(c)])
    l0 = np.concatenate([np.tile(load_vec, (n, 1)) for _, n, load_vec in schedule(c)])
    n = len(g["layer_id"])
    if (
        z.shape != (len(dt0) + 1, n)
        or not np.isfinite(z).all()
        or not np.array_equal(z[0], np.zeros(n))
        or r["time_s"][0] != 0
        or not np.allclose(dt, dt0, rtol=1e-12, atol=1e-12)
        or not np.array_equal(load, l0)
    ):
        raise ValueError("Invalid thermal server history")
    e = m["conduct_cells"]
    a = m["advection_cells"]
    rho_cp = c.air_density * c.air_cp
    cond = m["conductance_w_k"] * (z[1:, e[:, 0]] - z[1:, e[:, 1]])
    adv = m["advection_q_m3_s"] * rho_cp * z[1:, a[:, 0]]
    out = m["outlet_q_m3_s"] * rho_cp * z[1:, m["outlet_cells"]]
    inc = m["inlet_diffusion_w_k"] * z[1:, m["inlet_cells"]]
    amb = m["ambient_conductance_w_k"] * z[1:, m["ambient_cells"]]
    power = load @ m["source_w"].T
    cap = m["capacity_j_k"]
    local = np.diff(z, axis=0) * cap / dt[:, None] - power
    for j, (p, q) in enumerate(e):
        local[:, p] += cond[:, j]
        local[:, q] -= cond[:, j]
    for j, (p, q) in enumerate(a):
        local[:, p] += adv[:, j]
        local[:, q] -= adv[:, j]
    for vals, idx in ((out, m["outlet_cells"]), (inc, m["inlet_cells"]), (amb, m["ambient_cells"])):
        for j, p in enumerate(idx):
            local[:, p] += vals[:, j]
    # Independent mass ledger on the prescribed air-lane face flow.
    flow = np.zeros(n)
    np.add.at(flow, a[:, 0], m["advection_q_m3_s"])
    np.add.at(flow, a[:, 1], -m["advection_q_m3_s"])
    np.add.at(flow, m["outlet_cells"], m["outlet_q_m3_s"])
    np.add.at(flow, m["inlet_cells"], -m["inlet_q_m3_s"])
    input_j = float(power.sum(axis=1) @ dt)
    loss = out.sum(axis=1) + inc.sum(axis=1) + amb.sum(axis=1)
    stored = z @ cap
    area = c.length_m * c.width_m
    comp_volume = (
        sum(
            (c.cpu_thickness_m, c.gpu_thickness_m, c.ram_thickness_m)[k] * (b - a) * (e - d) * area
            for _, k, a, b, d, e in FOOTPRINTS
        )
        if c.control == "server"
        else 0.0
    )
    exact = np.array(
        [
            area * c.chassis_thickness_m,
            area * c.board_thickness_m,
            comp_volume,
            area * c.air_height_m - comp_volume,
        ]
    )
    native = np.bincount(g["layer_id"], weights=g["volume_m3"], minlength=4)
    total_flow = c.supply_m3_s if c.control != "rc" else 0.0
    component = m["source_w"].sum(axis=0)
    exact_source = (
        np.array([c.cpu_w, c.gpu_w, c.ram_w])
        if c.control == "server"
        else np.array([c.cpu_w, 0.0, 0.0])
    )
    d = {
        "mass_relative": float(np.max(abs(flow)) / max(total_flow, 1e-12)),
        "global_flow_relative": float(
            abs(m["outlet_q_m3_s"].sum() - total_flow) / max(total_flow, 1e-12)
        ),
        "local_energy_relative": float(np.max(abs(local)) / max(component.sum(), 1.0)),
        "global_energy_relative": float(abs(stored[-1] + loss @ dt - input_j) / max(input_j, 1.0)),
        "step_energy_relative": float(
            np.max(abs(np.diff(stored) + dt * (loss - power.sum(axis=1)))) / max(input_j, 1.0)
        ),
        "volume_relative": float(np.max(abs(native - exact) / np.maximum(exact, 1e-12))),
        "source_relative": float(
            np.max(abs(component - exact_source)) / max(exact_source.sum(), 1.0)
        ),
        "negative_rise": float(max(0.0, -z.min())),
        "input_j": input_j,
        "return_j": float(out.sum(axis=1) @ dt),
        "chassis_ambient_j": float(amb.sum(axis=1) @ dt),
        "inlet_diffusion_j": float(inc.sum(axis=1) @ dt),
        "stored_end_j": float(stored[-1]),
        "peak_rise_k": float(z.max()),
        "end_peak_rise_k": float(z[-1].max()),
        "cells": n,
        "steps": int(len(dt)),
    }
    if c.control == "server":
        for name, k in (("cpu", 0), ("gpu", 1), ("ram", 2)):
            mask = np.isin(g["component_id"], [item[0] for item in FOOTPRINTS if item[1] == k])
            d[name + "_peak_rise_k"] = float(z[:, mask].max())
        d["outlet_peak_rise_k"] = float(
            np.max(z[:, m["outlet_cells"]] @ m["outlet_q_m3_s"] / total_flow)
        )
    return d


def rc_exact(c, r):
    """Independent uniform two-node board/chassis transient exact solution."""
    if c.control != "rc" or c.gap_h <= 0:
        raise ValueError("RC control requires positive gap conductance")
    cb = c.board_thickness_m * c.board_rhocp
    cc = c.chassis_thickness_m * c.chassis_rhocp
    q = c.cpu_w / (c.width_m * c.length_m)
    h = c.gap_h
    rate = h * (1 / cb + 1 / cc)
    t = r["time_s"]
    on = c.stage1_s + c.stage2_s
    powered = np.minimum(t, on)
    diff = q / (cb * rate) * (-np.expm1(-rate * powered)) * np.exp(-rate * np.maximum(t - on, 0.0))
    mean = q * powered / (cb + cc)
    b = mean + cc / (cb + cc) * diff
    ch = mean - cb / (cb + cc) * diff
    numerical = np.column_stack(
        (
            r["temperature_rise_k"][:, r["layer_id"] == 1].mean(axis=1),
            r["temperature_rise_k"][:, r["layer_id"] == 0].mean(axis=1),
        )
    )
    exact = np.column_stack((b, ch))
    return {
        "relative_l2": float(np.linalg.norm(numerical - exact) / max(np.linalg.norm(exact), 1e-12))
    }


def plug_exact(c):
    """Independent stationary uniform advective air-outlet heating control."""
    if c.control != "plug":
        raise ValueError("Use plug control")
    g = grid(c)
    m = topology(c, g)
    a = matrix(c, g, m)
    air = np.flatnonzero(g["layer_id"] == 3)
    z = spsolve(a[air][:, air], m["source_w"][air, 0])
    full = np.zeros(len(g["layer_id"]))
    full[air] = z
    actual = float(full[m["outlet_cells"]] @ m["outlet_q_m3_s"] / c.supply_m3_s)
    exact = c.cpu_w / (c.supply_m3_s * c.air_density * c.air_cp)
    return {
        "outlet_rise_k": actual,
        "exact_outlet_rise_k": exact,
        "relative": float(abs(actual - exact) / max(exact, 1e-12)),
    }
