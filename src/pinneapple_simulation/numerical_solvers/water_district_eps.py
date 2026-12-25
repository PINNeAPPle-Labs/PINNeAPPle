"""Civil pressure-dependent extended-period water network. Quasi-steady, not water hammer."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

G = 9.80665
RHO = 998.2
LIMITATIONS = (
    "Synthetic civil water district, pressure-dependent demand, lumped Darcy resistance with "
    "prescribed constant friction factor, ideal pump head curve and check valve, prescribed control "
    "and tank level storage. Quasi-steady hydraulics; no pressure wave, air/cavitation, pipe rupture, "
    "water quality, pump controller dynamics, real infrastructure calibration or service certification."
)


@dataclass(frozen=True)
class WaterDistrictConfig:
    spacing_x_m: float = 350.0
    spacing_y_m: float = 280.0
    elevation_span_m: float = 9.0
    trunk_diameter_m: float = 0.24
    lateral_diameter_m: float = 0.17
    tank_area_m2: float = 650.0
    friction_factor: float = 0.024
    demand_factor: float = 1.0
    primary_head_m: float = 38.0
    backup_head_m: float = 53.0
    pump_shutoff_head_m: float = 29.0
    pump_curve_s2_m5: float = 4500.0
    initial_tank_head_m: float = 54.0
    service_head_m: float = 25.0
    valve_extra_k: float = 6.0
    duration_s: float = 28800.0
    outage_start_s: float = 10800.0
    outage_end_s: float = 18000.0
    valve_event_s: float = 14400.0
    steps: int = 96
    subdivisions: int = 1

    def validate(self):
        vals = [
            self.spacing_x_m,
            self.spacing_y_m,
            self.elevation_span_m,
            self.trunk_diameter_m,
            self.lateral_diameter_m,
            self.tank_area_m2,
            self.friction_factor,
            self.demand_factor,
            self.primary_head_m,
            self.backup_head_m,
            self.pump_shutoff_head_m,
            self.pump_curve_s2_m5,
            self.initial_tank_head_m,
            self.service_head_m,
            self.duration_s,
        ]
        if (
            not np.isfinite(vals).all()
            or min(vals) <= 0
            or not (
                0 <= self.outage_start_s < self.outage_end_s <= self.duration_s
                and 0 <= self.valve_event_s <= self.duration_s
                and self.valve_extra_k >= 0
                and isinstance(self.steps, int)
                and self.steps >= 1
                and isinstance(self.subdivisions, int)
                and 1 <= self.subdivisions <= 8
                and 42 < self.initial_tank_head_m < 70
                and self.elevation_span_m < 20
            )
        ):
            raise ValueError("unsupported civil network geometry, controls or operating domain")


def district(c):
    """Four by three distinct demand junctions, 17 loop links, two sources and tank."""
    c.validate()
    nodes = []
    for y in range(3):
        for x in range(4):
            z = 20 + c.elevation_span_m * (0.65 * x / 3 + 0.35 * y / 2)
            nodes.append([x * c.spacing_x_m, y * c.spacing_y_m, z])
    nodes.extend(
        [
            [-c.spacing_x_m, 0, 19.0],
            [4 * c.spacing_x_m, 2 * c.spacing_y_m, 24.0],
            [3 * c.spacing_x_m, 3 * c.spacing_y_m, 42.0],
        ]
    )
    nodes = np.asarray(nodes, float)
    demand = np.zeros(len(nodes))
    demand[:12] = (
        0.0025
        * c.demand_factor
        * np.asarray([0.9, 1.1, 1.0, 1.3, 0.8, 1.2, 1.4, 1.0, 1.2, 1.1, 1.5, 1.3])
    )
    edges = []
    diam = []
    kind = []
    for y in range(3):
        for x in range(4):
            j = y * 4 + x
            if x < 3:
                edges.append((j, j + 1))
                diam.append(c.trunk_diameter_m if y in (0, 2) else c.lateral_diameter_m)
                kind.append(2 if j == 5 else 0)
            if y < 2:
                edges.append((j, j + 4))
                diam.append(c.trunk_diameter_m if x in (0, 3) else c.lateral_diameter_m)
                kind.append(0)
    edges.extend([(12, 0), (13, 11), (11, 14)])
    diam.extend([c.trunk_diameter_m, c.trunk_diameter_m, c.trunk_diameter_m])
    kind.extend([1, 0, 0])
    # Optionally subdivide passive pipes with zero-demand hydraulic nodes. Pump and valve remain lumped.
    if c.subdivisions > 1:
        expanded_nodes = list(nodes)
        expanded_demand = list(demand)
        expanded_edges = []
        expanded_diam = []
        expanded_kind = []
        for (a, b), d, k in zip(edges, diam, kind, strict=True):
            if k == 0:
                chain = [a]
                for j in range(1, c.subdivisions):
                    chain.append(len(expanded_nodes))
                    expanded_nodes.append(nodes[a] + (nodes[b] - nodes[a]) * j / c.subdivisions)
                    expanded_demand.append(0.0)
                chain.append(b)
                expanded_edges.extend(zip(chain[:-1], chain[1:], strict=True))
                expanded_diam.extend([d] * c.subdivisions)
                expanded_kind.extend([0] * c.subdivisions)
            else:
                expanded_edges.append((a, b))
                expanded_diam.append(d)
                expanded_kind.append(k)
        nodes = np.asarray(expanded_nodes)
        demand = np.asarray(expanded_demand)
        edges, diam, kind = expanded_edges, expanded_diam, expanded_kind
    edges = np.asarray(edges, int)
    diam = np.asarray(diam, float)
    kind = np.asarray(kind, int)
    lengths = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1)
    area = np.pi * diam**2 / 4
    resistance = c.friction_factor * lengths / diam / (2 * G * area**2)
    incidence = np.zeros((len(nodes), len(edges)))
    incidence[edges[:, 0], np.arange(len(edges))] = -1
    incidence[edges[:, 1], np.arange(len(edges))] = 1
    return nodes, edges, diam, kind, lengths, area, resistance, incidence, demand


def requested_demand(c, base, t):
    # Smooth 8-hour district demand variation, identical controls on all grids.
    return base * (0.95 + 0.25 * np.sin(2 * np.pi * t / c.duration_s - 0.45))


def state(c, t, heads, net):
    nodes, edges, diam, kind, length, area, R, B, demand = net
    delta = heads[edges[:, 0]] - heads[edges[:, 1]]
    rr = R + np.where(
        kind == 2, np.where(t >= c.valve_event_s, c.valve_extra_k / (2 * G * area**2), 0), 0
    )
    q = np.sign(delta) * np.sqrt(np.abs(delta) / rr)
    pump = kind == 1
    on = not (c.outage_start_s <= t < c.outage_end_s)
    q[pump] = (
        np.sqrt(np.maximum(delta[pump] + c.pump_shutoff_head_m, 0) / (R[pump] + c.pump_curve_s2_m5))
        if on
        else 0.0
    )
    gain = np.zeros_like(q)
    gain[pump] = np.where(
        q[pump] > 0, c.pump_shutoff_head_m - c.pump_curve_s2_m5 * q[pump] ** 2, 0.0
    )
    pressure = heads - nodes[:, 2]
    request = requested_demand(c, demand, t)
    delivered = request * np.sqrt(np.clip(pressure / c.service_head_m, 0.0, 1.0))
    return q, gain, rr, request, delivered


def solve(c=WaterDistrictConfig()):
    net = district(c)
    nodes, edges, diam, kind, length, area, R, B, demand = net
    fixed = np.asarray([12, 13])
    free = np.setdiff1d(np.arange(len(nodes)), fixed)
    H = np.full(len(nodes), c.initial_tank_head_m)
    H[fixed] = [c.primary_head_m, c.backup_head_m]
    heads = []
    flows = []
    gains = []
    requested = []
    deliveries = []
    t0 = c.initial_tank_head_m
    dt = c.duration_s / c.steps
    times = np.linspace(0, c.duration_s, c.steps + 1)[1:]
    tank_prev = t0
    for right in times:
        # Midpoint control sample, implicit tank head at right end. No pressure-wave interpolation.
        t = right - dt / 2
        # Mixed head/flow equations avoid the singular derivative of sqrt(head drop) at zero flow.
        pump = kind == 1
        on = not (c.outage_start_s <= t < c.outage_end_s)
        rr = R.copy()
        if t >= c.valve_event_s:
            rr[kind == 2] += c.valve_extra_k / (2 * G * area[kind == 2] ** 2)
        Qguess = flows[-1] if flows else np.zeros(len(edges))
        accepted = None
        for open_pump in [True, False] if on else [False]:
            active = (~pump) | (pump & open_pump)
            idx = np.flatnonzero(active)

            def unpack(x, idx=idx, open_pump=open_pump, t=t, H=H, pump=pump):
                h = H.copy()
                h[free] = x[: len(free)] * 50.0
                q = np.zeros(len(edges))
                q[idx] = x[len(free) :] * 0.01
                gain = np.zeros(len(edges))
                if open_pump:
                    gain[pump] = c.pump_shutoff_head_m - c.pump_curve_s2_m5 * q[pump] ** 2
                request = requested_demand(c, demand, t)
                delivery = request * np.sqrt(
                    np.clip((h - nodes[:, 2]) / c.service_head_m, 0.0, 1.0)
                )
                return h, q, gain, request, delivery

            def residual(x, unpack=unpack, tank_prev=tank_prev, active=active, rr=rr):
                h, q, gain, request, delivery = unpack(x)
                bal = B @ q - delivery
                bal[14] -= c.tank_area_m2 * (h[14] - tank_prev) / dt
                drop = h[edges[:, 0]] - h[edges[:, 1]]
                return np.r_[bal[free] / 0.01, (drop + gain - rr * q * np.abs(q))[active] / 50.0]

            x0 = np.r_[H[free] / 50.0, Qguess[idx] / 0.01]
            fit = least_squares(residual, x0, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
            h, q, g, request, delivery = unpack(fit.x)
            drop = h[edges[:, 0]] - h[edges[:, 1]]
            valid = (
                q[pump].min() > 0
                if open_pump
                else (not on or (drop[pump] + c.pump_shutoff_head_m).max() <= 1e-7)
            )
            if valid and np.max(np.abs(residual(fit.x))) <= 1e-9:
                accepted = h, q, g, request, delivery
                break
        if accepted is None:
            raise RuntimeError(f"civil hydraulic mixed nonlinear solution failed at {t} s")
        H, q, g, request, delivery = accepted
        if not 42 < H[14] < 70 or np.min(H[:12] - nodes[:12, 2]) <= 0 or np.min(g) < 0:
            raise ValueError(
                "tank capacity, nonpositive service pressure or pump operating domain exceeded"
            )
        heads.append(H.copy())
        flows.append(q)
        gains.append(g)
        requested.append(request)
        deliveries.append(delivery)
        tank_prev = H[14]
    out = dict(
        nodes_m=nodes,
        edges=edges,
        diameter_m=diam,
        length_m=length,
        kind=kind,
        time_s=times,
        head_m=np.asarray(heads),
        flow_m3_s=np.asarray(flows),
        pump_gain_m=np.asarray(gains),
        requested_m3_s=np.asarray(requested),
        delivered_m3_s=np.asarray(deliveries),
    )
    audit(c, out)
    return out


def audit(c, out):
    """Replay constitutive pipe/pump, pressure demand, nodal and whole-network energy independently."""
    n, e, d, k, L, A, R, B, base = district(c)
    H, Q, P, Req, D = [
        np.asarray(out[key])
        for key in ("head_m", "flow_m3_s", "pump_gain_m", "requested_m3_s", "delivered_m3_s")
    ]
    t = np.asarray(out["time_s"])
    dt = c.duration_s / c.steps
    if (
        not np.array_equal(t, np.linspace(0, c.duration_s, c.steps + 1)[1:])
        or any(
            not np.array_equal(out[key], val)
            for key, val in (
                ("nodes_m", n),
                ("edges", e),
                ("diameter_m", d),
                ("length_m", L),
                ("kind", k),
            )
        )
        or H.shape != (c.steps, len(n))
        or Q.shape != (c.steps, len(e))
        or P.shape != Q.shape
        or Req.shape != H.shape
        or D.shape != H.shape
        or not all(np.isfinite(x).all() for x in (H, Q, P, Req, D))
        or not np.allclose(H[:, 12], c.primary_head_m, rtol=0, atol=1e-9)
        or not np.allclose(H[:, 13], c.backup_head_m, rtol=0, atol=1e-9)
        or np.min(H[:, :12] - n[:12, 2]) <= 0
        or np.min(H[:, 14]) <= 42
        or np.max(H[:, 14]) >= 70
    ):
        raise ValueError("native civil water geometry, timeline, heads or fields mismatch")
    mass = []
    energy = []
    constitutive = []
    pump = k == 1
    previous = c.initial_tank_head_m
    cumulative_supply = 0.0
    cumulative_delivered = 0.0
    for j, time in enumerate(t - dt / 2):
        h, q, p, req, deliv = H[j], Q[j], P[j], Req[j], D[j]
        req_exact = base * (0.95 + 0.25 * np.sin(2 * np.pi * time / c.duration_s - 0.45))
        d_exact = req_exact * np.sqrt(np.clip((h - n[:, 2]) / c.service_head_m, 0.0, 1.0))
        if not np.allclose(req, req_exact, atol=1e-11, rtol=1e-9) or not np.allclose(
            deliv, d_exact, atol=1e-11, rtol=1e-9
        ):
            raise ValueError("native requested/delivered pressure demand mismatch")
        rr = R.copy()
        if time >= c.valve_event_s:
            rr[k == 2] += c.valve_extra_k / (2 * G * A[k == 2] ** 2)
        drop = h[e[:, 0]] - h[e[:, 1]]
        loss = rr * q * np.abs(q)
        opened = pump & (q > 0)
        if c.outage_start_s <= time < c.outage_end_s:
            if np.any(np.abs(q[pump]) > 1e-12):
                raise ValueError("pump outage flux mismatch")
        elif np.any(q[pump] < 0) or np.any(
            (drop[pump] + c.pump_shutoff_head_m)[~opened[pump]] > 1e-7
        ):
            raise ValueError("pump check-valve mismatch")
        p_expected = np.zeros_like(p)
        p_expected[opened] = c.pump_shutoff_head_m - c.pump_curve_s2_m5 * q[opened] ** 2
        if not np.allclose(p, p_expected, rtol=1e-9, atol=1e-8) or np.min(p) < 0:
            raise ValueError("pump head curve mismatch")
        active = (~pump) | opened
        constitutive.append(float(np.max(np.abs(drop[active] + p[active] - loss[active]))))
        # Explicit sum of oriented edge fluxes independent of incidence matrix multiplication.
        inflow = np.zeros(len(n))
        np.add.at(inflow, e[:, 0], -q)
        np.add.at(inflow, e[:, 1], q)
        storage = c.tank_area_m2 * (h[14] - previous) / dt
        previous = h[14]
        bal = inflow - deliv
        bal[14] -= storage
        free = np.ones(len(n), bool)
        free[[12, 13]] = False
        mass.append(float(np.max(np.abs(bal[free]))))
        supply = -inflow[[12, 13]]
        cumulative_supply += dt * sum(supply)
        cumulative_delivered += dt * deliv.sum()
        # Head-power balance in Watts (hydraulic potential plus pump power = sink work, tank work, pipe dissipation).
        source = np.dot(supply, h[[12, 13]]) + np.dot(q, p)
        sink = np.dot(deliv, h) + storage * h[14] + np.dot(q, loss)
        energy.append(float(abs(source - sink) * RHO * G))
    storage_volume = c.tank_area_m2 * (H[-1, 14] - c.initial_tank_head_m)
    volume_error = abs(cumulative_supply - cumulative_delivered - storage_volume)
    if max(mass) > 1e-8 or max(energy) > 1e-4 or max(constitutive) > 1e-6 or volume_error > 1e-3:
        raise ValueError("independent hydraulic conservation screen failed")
    pressure = H[:, :12] - n[:12, 2]
    return {
        "max_node_mass_residual_m3_s": max(mass),
        "max_energy_residual_w": max(energy),
        "max_pipe_head_residual_m": max(constitutive),
        "volume_residual_m3": float(volume_error),
        "supply_volume_m3": float(cumulative_supply),
        "delivered_volume_m3": float(cumulative_delivered),
        "requested_volume_m3": float(Req.sum() * dt),
        "tank_volume_change_m3": float(storage_volume),
        "minimum_pressure_head_m": float(pressure.min()),
        "final_mean_pressure_head_m": float(pressure[-1].mean()),
        "final_tank_head_m": float(H[-1, 14]),
        "minimum_tank_head_m": float(H[:, 14].min()),
        "peak_velocity_m_s": float(np.max(np.abs(Q) / A)),
        "junctions": len(n),
        "links": len(e),
        "steps": len(t),
    }


def series_limit(head_in_m, head_out_m, resistance):
    """Constant-resistance serial pipes, independent exact closed form."""
    R = np.asarray(resistance, float)
    if min(R) <= 0:
        raise ValueError("positive serial resistance")
    delta = head_in_m - head_out_m
    q = np.sign(delta) * np.sqrt(abs(delta) / R.sum())
    heads = head_in_m - np.r_[0.0, np.cumsum(R * q * abs(q))]
    return float(q), heads


def independent_snapshot(c, out, index):
    """Independent flow-only cycle/null-space reference at frozen delivered demand/tank head."""
    from scipy.linalg import null_space

    n, e, d, k, L, A, R, B, base = district(c)
    t = out["time_s"][index] - c.duration_s / c.steps / 2
    h_native = out["head_m"][index]
    demand = out["delivered_m3_s"][index]
    fixed = np.asarray([12, 13, 14])
    free = np.setdiff1d(np.arange(len(n)), fixed)
    pump = k == 1
    on = not (c.outage_start_s <= t < c.outage_end_s)
    rr = R.copy()
    if t >= c.valve_event_s:
        rr[k == 2] += c.valve_extra_k / (2 * G * A[k == 2] ** 2)
    # Enforce mass exactly by decomposition q=qpart+N z. Loop gradients contain known source heads.
    for open_pump in [True, False] if on else [False]:
        active = (~pump) | (pump & open_pump)
        M = B[free][:, active]
        F = B[fixed][:, active]
        part = np.linalg.lstsq(M, demand[free], rcond=None)[0]
        N = null_space(M)
        constant = F.T @ h_native[fixed]
        rp = rr[active].copy()
        p0 = np.zeros(len(rp))
        if open_pump:
            rp[pump[active]] += c.pump_curve_s2_m5
            p0[pump[active]] = c.pump_shutoff_head_m

        def gradient(z, N=N, part=part, rp=rp, p0=p0, constant=constant):
            flow = part + N @ (z * 0.01)
            return N.T @ (rp * flow * np.abs(flow) - p0 + constant) / 50.0

        fit = least_squares(
            gradient, np.zeros(N.shape[1]), xtol=1e-13, gtol=1e-13, ftol=1e-13, max_nfev=400
        )
        q = np.zeros(len(e))
        q[active] = part + N @ (fit.x * 0.01)
        h = h_native.copy()
        h[free] = np.linalg.lstsq(
            M.T, -(rp * q[active] * np.abs(q[active]) - p0 + constant), rcond=None
        )[0]
        drop = h[e[:, 0]] - h[e[:, 1]]
        valid = (
            q[pump].min() > 0
            if open_pump
            else (not on or (drop[pump] + c.pump_shutoff_head_m).max() <= 1e-7)
        )
        if valid and np.max(np.abs(gradient(fit.x))) < 1e-9:
            return {
                "max_head_difference_m": float(np.max(np.abs(h - h_native))),
                "max_flow_difference_m3_s": float(np.max(np.abs(q - out["flow_m3_s"][index]))),
            }
    raise ValueError("independent flow-cycle snapshot did not converge")
