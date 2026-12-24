"""Conservative two-pass TEMA-E-like thermal network with explicit tube rows.

The geometry and path connectivity are resolved; the momentum closure is
Bell-Delaware/Darcy, NOT a resolved shell or header Navier-Stokes calculation.
Each shell compartment crosses actual triangular-lattice tube rows, with
alternating baffle window direction. Tube groups contain identical tubes of
one row; the return header mixes the first pass before the second. Constant
water properties and quasi-steady hydraulic losses. No flow-induced vibration,
local wake, leakage jet, multiphase, mechanical or TEMA qualification.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, pi, sqrt

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from pinneapple_physics.closed_form.heat_exchanger import gnielinski

from .fluid_properties import fluid_properties
from .shell_side_bell_delaware import ShellBundle, bell_delaware
from .thermal_hydraulics import duct_hydraulics

LIMITATIONS = (
    "Row-mixed finite volumes with two tube passes and alternating shell crossflow compartments; "
    "Bell-Delaware shell and Darcy tube hydraulic closures, not 3-D CFD. Headers perfectly mixed; "
    "constant water properties at inlet-mean reference temperature; no wall thermal capacity, local "
    "leakage/bypass flow resolution, two-phase, vibration, plant calibration or design certification."
)


@dataclass(frozen=True)
class BaffledShellTubeConfig:
    shell_id_m: float = 0.489
    tube_od_m: float = 0.01905
    tube_wall_m: float = 0.00165
    pitch_ratio: float = 1.25
    length_m: float = 4.877
    n_tubes: int = 200
    n_baffles: int = 15
    baffle_cut: float = 0.25
    axial_subcells: int = 3
    shell_subcells: int = 2
    hot_mass_kg_s: float = 20.0
    cold_mass_kg_s: float = 25.0
    hot_inlet_k: float = 318.15
    cold_inlet_k: float = 302.15
    wall_k_w_mk: float = 50.0
    hot_fouling_m2k_w: float = 8.8e-5
    cold_fouling_m2k_w: float = 1.76e-4
    thermal_factor: float = 1.0
    roughness_m: float = 4.5e-5
    time_s: float = 240.0
    time_steps: int = 120

    def __post_init__(self):
        for f in ("n_tubes", "n_baffles", "axial_subcells", "shell_subcells", "time_steps"):
            if type(getattr(self, f)) is not int or getattr(self, f) <= 0:
                raise ValueError(f"{f} must be a positive integer")
        values = np.array(
            [
                self.shell_id_m,
                self.tube_od_m,
                self.tube_wall_m,
                self.pitch_ratio,
                self.length_m,
                self.baffle_cut,
                self.hot_mass_kg_s,
                self.cold_mass_kg_s,
                self.hot_inlet_k,
                self.cold_inlet_k,
                self.wall_k_w_mk,
                self.time_s,
            ]
        )
        if (
            not np.all(np.isfinite(values))
            or np.min(values) <= 0
            or self.n_tubes % 2
            or self.n_tubes < 8
            or self.n_baffles < 2
        ):
            raise ValueError(
                "Invalid positive geometry/operating parameters or unequal two-pass tube count"
            )
        if not (
            1.15 <= self.pitch_ratio <= 1.8
            and 0.15 <= self.baffle_cut <= 0.4
            and self.tube_id_m > 0
            and 273.15 < self.cold_inlet_k < self.hot_inlet_k < 368.15
            and self.axial_subcells <= 32
            and self.shell_subcells <= 16
            and self.n_baffles <= 40
            and self.n_tubes <= 500
            and self.time_steps <= 4000
        ):
            raise ValueError("Outside declared water/shell/lattice/discretization domain")
        if not all(
            np.isfinite(v) and v >= 0
            for v in (
                self.hot_fouling_m2k_w,
                self.cold_fouling_m2k_w,
                self.roughness_m,
                self.thermal_factor,
            )
        ):
            raise ValueError("Invalid thermal resistance or multiplier")
        if not (0.15 * self.shell_id_m <= self.baffle_spacing_m <= self.shell_id_m):
            raise ValueError("Baffle spacing outside supported geometric interval")

    @property
    def tube_id_m(self):
        return self.tube_od_m - 2 * self.tube_wall_m

    @property
    def baffle_spacing_m(self):
        return self.length_m / (self.n_baffles + 1)


def tube_layout(c):
    """Actual equal-count, mirrored triangular tube lattice; y is crossflow direction."""
    pitch = c.pitch_ratio * c.tube_od_m
    dy = sqrt(3) * pitch / 2
    radius = c.shell_id_m / 2 - c.tube_od_m / 2 - 0.002
    candidates = []
    for j in range(ceil(radius / dy)):
        y = (j + 0.5) * dy
        for i in range(-ceil(radius / pitch), ceil(radius / pitch) + 1):
            z = (i + 0.5 * (j % 2)) * pitch
            if y * y + z * z <= radius * radius:
                candidates.append((y, z))
    # Nearest-to-axis selection on the positive half, mirrored exactly.
    candidates.sort(key=lambda v: (v[0] ** 2 + v[1] ** 2, abs(v[1]), v[1]))
    half = np.array(candidates[: c.n_tubes // 2])
    if len(half) != c.n_tubes // 2:
        raise ValueError("Requested tube count does not fit the specified shell and pitch")
    centers = np.concatenate((-half, half), axis=0)
    # Mirroring the vector rather than the row alone preserves lattice spacing in z.
    # Across the parting plane the minimum row spacing is dy; enforce a staggered
    # row shift for nearest opposite inner tubes to keep physical tube clearance.
    centers[: len(half), 1] += pitch / 2
    if np.max(np.linalg.norm(centers, axis=1)) + c.tube_od_m / 2 >= c.shell_id_m / 2:
        raise ValueError("Pass divider staggering conflicts with shell boundary")
    distance = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    if distance.min() < c.tube_od_m * (1 + 1e-8):
        raise ValueError("Overlapping tube layout")
    ys, index = np.unique(centers[:, 0], return_inverse=True)
    counts = np.bincount(index)
    if counts[ys < 0].sum() != counts[ys > 0].sum():
        raise ValueError("Unequal pass tube counts")
    return centers, ys, index, counts


def coefficients(c, centers):
    # Use the same physical water property source for both closures, frozen at
    # inlet-average temperature. This is deliberately not local-property CFD.
    ref = (c.hot_inlet_k + c.cold_inlet_k) / 2 - 273.15
    prop = fluid_properties("water", ref)
    otl = 2 * np.max(np.linalg.norm(centers, axis=1)) + c.tube_od_m
    bundle = ShellBundle(
        c.shell_id_m,
        c.n_tubes,
        c.tube_od_m,
        c.pitch_ratio * c.tube_od_m,
        c.baffle_spacing_m,
        c.baffle_cut,
        bundle_diameter=otl,
    )
    sh = bell_delaware(bundle, c.hot_mass_kg_s, prop, c.length_m, c.n_baffles)
    tube = duct_hydraulics(
        c.cold_mass_kg_s / (c.n_tubes / 2),
        prop.density_kg_m3,
        prop.viscosity_pa_s,
        pi * c.tube_id_m**2 / 4,
        c.tube_id_m,
        c.length_m,
        roughness=c.roughness_m,
        minor_k=0.0,
    )
    re = tube["reynolds"]
    if not 3000 <= re <= 5e6 or sh["areas"]["window_m2"] <= 0 or sh["pressure_drop_pa"] <= 0:
        raise ValueError("Closure outside declared turbulent tube or positive shell geometry")
    ht = gnielinski(re, prop.prandtl)["nu"] * prop.conductivity_w_mk / c.tube_id_m
    ho = sh["h_w_m2k"]
    di, do = c.tube_id_m, c.tube_od_m
    u = c.thermal_factor / (
        1 / ho
        + c.hot_fouling_m2k_w
        + do * np.log(do / di) / (2 * c.wall_k_w_mk)
        + do / di * (1 / ht + c.cold_fouling_m2k_w)
    )
    # Explicit header/entrance/exit loss coefficient (illustrative, not fitted).
    tube_dp = (
        2 * tube["pressure_drop_pa"] + 2.5 * prop.density_kg_m3 * tube["velocity_m_s"] ** 2 / 2
    )
    return prop, sh, tube, float(u), float(tube_dp)


def network(c):
    """Return geometry-derived conservative graph (all quantities SI)."""
    centers, ys, row_index, counts = tube_layout(c)
    prop, sh, tube, u, tube_dp = coefficients(c, centers)
    nr = len(ys)
    nb = c.n_baffles + 1
    nx = nb * c.axial_subcells
    ns = c.shell_subcells
    n_shell = nb * nr * ns
    n = n_shell + nr * nx
    dx = c.length_m / nx
    xs = (np.arange(nx) + 0.5) * dx
    row_z = np.array(
        [
            centers[np.flatnonzero(row_index == r)[len(np.flatnonzero(row_index == r)) // 2], 1]
            for r in range(nr)
        ]
    )
    # Shell fluid cross-sectional row volume is derived from actual circular
    # chord strip area minus actual displaced tube volumes. No hidden porosity.
    edges = np.r_[-c.shell_id_m / 2, (ys[:-1] + ys[1:]) / 2, c.shell_id_m / 2]
    R = c.shell_id_m / 2

    def integral(y):
        return y * np.sqrt(np.maximum(0, R * R - y * y)) + R * R * np.arcsin(np.clip(y / R, -1, 1))

    shell_area = np.diff(integral(edges)) - counts * pi * c.tube_od_m**2 / 4
    if np.any(shell_area <= 0):
        raise ValueError("Nonpositive shell row fluid volume")
    qr = np.zeros((n, 3))
    region = np.zeros(n, int)
    cap = np.zeros(n)
    flow = np.zeros(n)
    source = np.zeros(n)
    shell_order = []
    shell_ids = np.arange(n_shell).reshape(nb, nr, ns)
    tube_ids = np.arange(n_shell, n).reshape(nr, nx)
    cp = prop.cp_j_kgk
    rho = prop.density_kg_m3
    for b in range(nb):
        order = range(nr) if b % 2 == 0 else range(nr - 1, -1, -1)
        for r in order:
            for s in range(ns):
                i = shell_ids[b, r, s]
                shell_order.append(i)
                # Representative at a geometric gap outside the outermost actual tube.
                outer = np.max(centers[row_index == r, 1]) + c.tube_od_m / 2
                wall = sqrt(max(R * R - ys[r] ** 2, 0))
                z = (outer + wall) / 2
                width = edges[r + 1] - edges[r]
                y = ys[r] + ((s + 0.5) / ns - 0.5) * min(width * 0.30, 0.001)
                qr[i] = [(b + 0.5) * c.baffle_spacing_m, y, z]
                cap[i] = rho * cp * shell_area[r] * c.baffle_spacing_m / ns
                flow[i] = c.hot_mass_kg_s * cp
    for r in range(nr):
        ids = tube_ids[r]
        qr[ids] = np.column_stack((xs, np.full(nx, ys[r]), np.full(nx, row_z[r])))
        region[ids] = 1 if ys[r] < 0 else 2
        cap[ids] = rho * cp * counts[r] * pi * c.tube_id_m**2 / 4 * dx
        flow[ids] = c.cold_mass_kg_s * counts[r] / (c.n_tubes / 2) * cp
    # Advection edges destination, source, capacity rate; inlet source as -1.
    adv = []
    for k, i in enumerate(shell_order):
        if k == 0:
            source[i] = flow[i] * c.hot_inlet_k
        else:
            adv.append((i, shell_order[k - 1], flow[i]))
    first = np.where(ys < 0)[0]
    second = np.where(ys > 0)[0]
    for r in first:
        ids = tube_ids[r]
        source[ids[0]] = flow[ids[0]] * c.cold_inlet_k
        adv.extend((j, i, flow[j]) for i, j in zip(ids[:-1], ids[1:], strict=True))
    for r in second:
        ids = tube_ids[r]
        # Mass-weighted complete header mixing, no fictitious single-row return.
        adv.extend(
            (ids[-1], tube_ids[f, -1], flow[ids[-1]] * counts[f] / (c.n_tubes / 2)) for f in first
        )
        adv.extend((j, i, flow[j]) for i, j in zip(ids[:0:-1], ids[-2::-1], strict=True))
    # Each shell subcell sees the full bank-row axial area fraction in its compartment.
    # Coupling distributes equally over subcells; refining axial quadrature leaves
    # total real tube area fixed.
    heat = []
    for b in range(nb):
        for r in range(nr):
            for t in range(c.axial_subcells):
                j = tube_ids[r, b * c.axial_subcells + t]
                for s in range(ns):
                    heat.append((shell_ids[b, r, s], j, u * pi * c.tube_od_m * counts[r] * dx / ns))
    # Hydraulic losses are correlation-derived path coordinates, not local pressure CFD.
    pressure = np.zeros(n)
    shp = sh["pressure_drop_pa"]
    pressure[np.array(shell_order)] = shp * (np.arange(n_shell) + 0.5) / n_shell
    fric = tube["pressure_drop_pa"]
    minor = tube_dp - 2 * fric
    for r in first:
        pressure[tube_ids[r]] = minor / 5 + fric * xs / c.length_m
    for r in second:
        pressure[tube_ids[r]] = fric + minor * 0.8 + fric * (1 - xs / c.length_m)
    outlet = np.r_[shell_order[-1], tube_ids[second, 0]]
    return dict(
        centers=centers,
        row_y=ys,
        row_index=row_index,
        row_counts=counts,
        query_m=qr,
        region=region,
        capacity_j_k=cap,
        capacity_rate_w_k=flow,
        source_w=source,
        advection=np.asarray(adv, float),
        exchange=np.asarray(heat, float),
        shell_ids=shell_ids,
        tube_ids=tube_ids,
        shell_order=np.asarray(shell_order),
        outlet_ids=outlet,
        pressure_loss_pa=pressure,
        shell_dp_pa=float(shp),
        tube_dp_pa=tube_dp,
        u_w_m2k=u,
        tube_re=float(tube["reynolds"]),
        shell_re=float(sh["reynolds"]),
        cp_j_kgk=float(cp),
        rho_kg_m3=float(rho),
        total_heat_area_m2=pi * c.tube_od_m * c.n_tubes * c.length_m,
        shell_volume_m3=float(shell_area.sum() * c.length_m),
    )


def solve(c):
    g = network(c)
    n = len(g["region"])
    cap = g["capacity_j_k"]
    flow = g["capacity_rate_w_k"]
    src = g["source_w"]
    a, b, w = g["advection"].T
    i, j, k = g["exchange"].T
    a, b, i, j = map(lambda x: x.astype(int), (a, b, i, j))
    rows = np.r_[np.arange(n), a, i, j, i, j]
    cols = np.r_[np.arange(n), b, i, j, j, i]
    data = np.r_[flow, -w, k, k, -k, -k]
    mat = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()
    steady = splu(mat).solve(src)
    dt = c.time_s / c.time_steps
    lu = splu(mat + diags(cap / dt, format="csc"))
    t = np.empty((c.time_steps + 1, n))
    t[0] = c.cold_inlet_k
    for m in range(c.time_steps):
        t[m + 1] = lu.solve(src + cap * t[m] / dt)
    return {
        **g,
        "time_s": np.linspace(0, c.time_s, c.time_steps + 1),
        "temperature_k": t,
        "steady_temperature_k": steady,
    }


def audit(c, result):
    """Independent per-CV thermal balance, separate inlet/outlet energy accounting."""
    g = network(c)
    t = np.asarray(result["temperature_k"])
    steady = np.asarray(result["steady_temperature_k"])
    if (
        t.shape != (c.time_steps + 1, len(g["region"]))
        or steady.shape != t.shape[1:]
        or not np.isfinite(t).all()
        or not np.isfinite(steady).all()
    ):
        raise ValueError("Invalid native temperature history")
    for key, val in g.items():
        if not np.allclose(np.asarray(result[key]), np.asarray(val), rtol=1e-11, atol=1e-9):
            raise ValueError(f"Native geometry or hydraulic coefficient mismatch: {key}")
    times = np.asarray(result["time_s"])
    if not np.allclose(times, np.linspace(0, c.time_s, c.time_steps + 1)) or not np.allclose(
        t[0], c.cold_inlet_k
    ):
        raise ValueError("Invalid native time or initial condition")
    if (
        min(t.min(), steady.min()) < c.cold_inlet_k - 1e-8
        or max(t.max(), steady.max()) > c.hot_inlet_k + 1e-8
    ):
        raise ValueError("Passive energy temperature envelope violated")
    cap = g["capacity_j_k"]
    flow = g["capacity_rate_w_k"]
    src = g["source_w"]

    dest, origin, adv_capacity = g["advection"].T
    left, right, conductance = g["exchange"].T
    dest, origin, left, right = (v.astype(int) for v in (dest, origin, left, right))

    def rate(v):
        rhs = src - flow * v
        np.add.at(rhs, dest, adv_capacity * v[origin])
        heat = conductance * (v[left] - v[right])
        np.add.at(rhs, left, -heat)
        np.add.at(rhs, right, heat)
        return rhs

    rr = np.array([rate(v) for v in t[1:]])
    storage = np.diff(t, axis=0) * cap / (c.time_s / c.time_steps)
    scale = (
        max(c.hot_mass_kg_s, c.cold_mass_kg_s) * g["cp_j_kgk"] * (c.hot_inlet_k - c.cold_inlet_k)
    )
    # Independent capacity-rate (constant cp) accounting at each fluid volume.
    incoming = np.zeros_like(flow)
    outgoing = np.zeros_like(flow)
    for i, j, w in g["advection"]:
        incoming[int(i)] += w
        outgoing[int(j)] += w
    inlet = np.where(src > 0, flow, 0.0)
    outlet_rates = np.zeros_like(flow)
    outlet_rates[g["outlet_ids"]] = flow[g["outlet_ids"]]
    mass_error = float(
        max(np.max(abs(incoming + inlet - flow)), np.max(abs(outgoing + outlet_rates - flow)))
        / flow.max()
    )
    area_error = abs(g["exchange"][:, 2].sum() - g["total_heat_area_m2"] * g["u_w_m2k"]) / max(
        g["total_heat_area_m2"] * g["u_w_m2k"], 1.0
    )
    if max(mass_error, area_error) > 1e-10:
        raise ValueError("Flow or exchange-area ledger failed")
    local = float(np.max(abs(rr - storage)) / scale)
    steady_error = float(np.max(abs(rate(steady))) / scale)
    out = g["outlet_ids"]
    cp = g["cp_j_kgk"]
    q_in = cp * (c.hot_mass_kg_s * c.hot_inlet_k + c.cold_mass_kg_s * c.cold_inlet_k)
    boundary = q_in - t[1:, out] @ flow[out]
    total = float(np.max(abs(storage.sum(1) - boundary)) / scale)
    duty_hot = cp * c.hot_mass_kg_s * (c.hot_inlet_k - steady[out[0]])
    duty_cold = float(steady[out[1:]] @ flow[out[1:]] - cp * c.cold_mass_kg_s * c.cold_inlet_k)
    steady_balance = abs(duty_hot - duty_cold) / scale
    # Classical ideal 1-shell/2-tube-pass epsilon-NTU comparison using the
    # same overall U, not an experimental result or fit to the graph.
    cmin = cp * min(c.hot_mass_kg_s, c.cold_mass_kg_s)
    cmax = cp * max(c.hot_mass_kg_s, c.cold_mass_kg_s)
    cr = cmin / cmax
    ntu = g["u_w_m2k"] * g["total_heat_area_m2"] / cmin
    root = np.sqrt(1 + cr * cr)
    ex = np.exp(-ntu * root)
    eff = 0.0 if ntu == 0.0 else 2 / (1 + cr + root * (1 + ex) / (1 - ex))
    ntu_duty = eff * cmin * (c.hot_inlet_k - c.cold_inlet_k)

    gerr = max(local, steady_error, total, steady_balance)
    if gerr > 1e-9:
        raise ValueError(f"Native energy conservation residual {gerr:.3e}")
    return dict(
        mass_relative=mass_error,
        exchange_area_relative=float(area_error),
        local_energy_relative=local,
        steady_cell_relative=steady_error,
        global_energy_relative=total,
        steady_duty_relative=steady_balance,
        heat_duty_w=duty_hot,
        analytic_ideal_ntu_duty_w=float(ntu_duty),
        analytic_ideal_ntu_relative_difference=float(
            abs(duty_hot - ntu_duty) / max(1.0, abs(ntu_duty))
        ),
        hot_outlet_k=float(steady[out[0]]),
        cold_outlet_k=float(steady[out[1:]] @ flow[out[1:]] / (cp * c.cold_mass_kg_s)),
        shell_dp_pa=g["shell_dp_pa"],
        tube_dp_pa=g["tube_dp_pa"],
        u_w_m2k=g["u_w_m2k"],
        max_transient_to_steady_k=float(np.max(abs(t[-1] - steady))),
        nodes=len(cap),
        n_tubes=c.n_tubes,
        shell_volume_m3=g["shell_volume_m3"],
    )
