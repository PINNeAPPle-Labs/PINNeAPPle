"""Stationary civilian furnace thermal-load educational model.

Prescribed heating power and divergence-free mixing, no resolved combustion,
flame, chemistry, burner design, reacting flow or velocity prediction. 2D
per-unit-depth gas/solid finite volumes with sensible energy and effective
local gray thermal exchange. No real furnace calibration or safety claim.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

SIGMA = 5.670374419e-8


@dataclass(frozen=True)
class FurnaceThermalConfig:
    length_m: float = 3.0
    height_m: float = 1.6
    stock_fraction: float = 0.18
    heat_power_w: float = 9000.0
    circulation_m2_s: float = 0.12
    interface_h: float = 28.0
    duration_s: float = 480.0
    steps: int = 120
    nx: int = 24
    stock_ny: int = 6
    gas_ny: int = 12
    control: str = "normal"

    def __post_init__(self):
        if not (
            2 <= self.length_m <= 4
            and 1.2 <= self.height_m <= 2
            and 0.12 <= self.stock_fraction <= 0.24
            and 0 <= self.heat_power_w <= 14000
            and 0 <= self.circulation_m2_s <= 0.25
            and 10 <= self.interface_h <= 55
            and 240 <= self.duration_s <= 720
            and 12 <= self.steps <= 1920
            and 4 <= self.nx <= 96
            and 2 <= self.stock_ny <= 20
            and 3 <= self.gas_ny <= 48
            and self.control in ("normal", "insulated", "diffusion")
        ):
            raise ValueError("Outside prescribed stationary thermal laboratory domain")


def setup(c):
    ys = c.height_m * c.stock_fraction
    x = np.linspace(0, c.length_m, c.nx + 1)
    y = np.r_[np.linspace(0, ys, c.stock_ny + 1), np.linspace(ys, c.height_m, c.gas_ny + 1)[1:]]
    dx = np.diff(x)
    dy = np.diff(y)
    xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel()))
    ids = np.arange(len(points)).reshape(xx.shape)
    volume = (dx[:, None] * dy[None, :]).ravel()
    solid = points[:, 1] < ys
    capacity = volume * np.where(solid, 4e6, 850.0)
    k = np.where(solid, 34.0, 0.55)
    if c.control == "diffusion":
        # Separate mathematical uniform-medium diffusion control.
        capacity = volume * 1000.0
        k = np.full(len(points), 5.0)
    rows = []
    cols = []
    vals = []
    mix = np.zeros(len(points))

    def add(i, j, v):
        rows.append(i)
        cols.append(j)
        vals.append(v)

    def link(i, j, g):
        add(i, i, g)
        add(j, j, g)
        add(i, j, -g)
        add(j, i, -g)

    def adv(i, j, q):
        mix[i] += q
        mix[j] -= q
        # Conserved positive volumetric transport times prescribed gas rho cp.
        up = i if q >= 0 else j
        add(i, up, 850 * q)
        add(j, up, -850 * q)

    psi = np.zeros((len(x), len(y)))
    if c.control == "normal":
        psi[:, c.stock_ny :] = (
            c.circulation_m2_s
            * np.sin(np.pi * x[:, None] / c.length_m)
            * np.sin(np.pi * (y[None, c.stock_ny :] - ys) / (c.height_m - ys))
        )
        psi[[0, -1], :] = 0
        psi[:, [c.stock_ny, -1]] = 0
    pair_i = []
    pair_j = []
    pair_h = []
    pair_e = []
    for i in range(c.nx):
        for j in range(len(dy)):
            a = ids[i, j]
            if i + 1 < c.nx:
                b = ids[i + 1, j]
                link(a, b, dy[j] / (dx[i] / (2 * k[a]) + dx[i + 1] / (2 * k[b])))
                if j >= c.stock_ny:
                    adv(a, b, psi[i + 1, j + 1] - psi[i + 1, j])
            if j + 1 < len(dy):
                b = ids[i, j + 1]
                if j == c.stock_ny - 1 and c.control != "diffusion":
                    # Effective local gray exchange between metal and adjacent gas.
                    pair_i.append(a)
                    pair_j.append(b)
                    pair_h.append(c.interface_h * dx[i])
                    pair_e.append(0.12 * SIGMA * dx[i])
                else:
                    link(a, b, dx[i] / (dy[j] / (2 * k[a]) + dy[j + 1] / (2 * k[b])))
                if j >= c.stock_ny:
                    adv(a, b, -(psi[i + 1, j + 1] - psi[i, j + 1]))
    L = coo_matrix((vals, (rows, cols)), shape=(len(points), len(points))).tocsr()
    h = np.zeros(len(points))
    e = np.zeros(len(points))
    if c.control == "normal":
        for i in range(c.nx):
            h[ids[i, 0]] += 3 * dx[i]
            h[ids[i, -1]] += 13 * dx[i]
            e[ids[i, -1]] += 0.05 * SIGMA * dx[i]
        for j in range(len(dy)):
            h[ids[[0, -1], j]] += (3 if j < c.stock_ny else 13) * dy[j]
            if j >= c.stock_ny:
                e[ids[[0, -1], j]] += 0.05 * SIGMA * dy[j]
    # Fixed prescribed heat distribution in gas, not flame or burner.
    weights = (
        np.where(
            solid,
            0.0,
            np.exp(
                -(((points[:, 0] / c.length_m - 0.48) / 0.30) ** 2)
                - ((points[:, 1] - ys) / (c.height_m - ys) - 0.57) ** 2 / 0.18
            ),
        )
        * volume
    )
    weights /= weights.sum()
    return dict(
        points=points,
        volume=volume,
        solid=solid,
        capacity=capacity,
        mix=mix,
        L=L,
        pair_i=np.array(pair_i, int),
        pair_j=np.array(pair_j, int),
        pair_h=np.array(pair_h),
        pair_e=np.array(pair_e),
        wall_h=h,
        wall_e=e,
        weights=weights,
        x_edges=x,
        y_edges=y,
    )


def exchanges(T, s):
    sink = 550.0
    i, j = s["pair_i"], s["pair_j"]
    h, e = s["pair_h"], s["pair_e"]
    p = h * (T[i] - T[j]) + e * (T[i] ** 4 - T[j] ** 4)
    wall = s["wall_h"] * (T - sink) + s["wall_e"] * (T**4 - sink**4)
    f = wall.copy()
    np.add.at(f, i, p)
    np.add.at(f, j, -p)
    return f, p, wall


def jacobian(T, s):
    i, j = s["pair_i"], s["pair_j"]
    h, e = s["pair_h"], s["pair_e"]
    a = h + 4 * e * T[i] ** 3
    b = h + 4 * e * T[j] ** 3
    N = len(T)
    return coo_matrix(
        (np.r_[a, b, -b, -a], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(N, N)
    ).tocsr() + diags(s["wall_h"] + 4 * s["wall_e"] * T**3)


def solve(c):
    s = setup(c)
    N = len(s["points"])
    time = np.linspace(0, c.duration_s, c.steps + 1)
    dt = c.duration_s / c.steps
    T = np.empty((len(time), N))
    T[0] = 650.0
    if c.control == "diffusion":
        T[0] += 20 * np.cos(np.pi * s["points"][:, 0] / c.length_m)
    source = np.zeros(c.steps)
    if c.control != "diffusion":
        source[:] = c.heat_power_w * (time[:-1] + dt / 2 < 2 * c.duration_s / 3)
    wall = np.zeros(c.steps)
    stock_exchange = np.zeros(c.steps)
    residual = np.zeros(c.steps)
    A = diags(s["capacity"] / dt) + s["L"]
    for k in range(c.steps):
        rhs = s["capacity"] / dt * T[k] + source[k] * s["weights"]
        u = T[k].copy()
        for _ in range(16):
            f, p, q = exchanges(u, s)
            r = A @ u + f - rhs
            delta = spsolve(A + jacobian(u, s), -r)
            u += delta
            if np.max(abs(delta)) < 1e-9:
                break
        else:
            raise RuntimeError("Thermal exchange Newton did not converge")
        T[k + 1] = u
        f, p, q = exchanges(u, s)
        local = s["capacity"] * (u - T[k]) / dt + s["L"] @ u + f - source[k] * s["weights"]
        residual[k] = np.max(abs(local))
        wall[k] = q.sum()
        stock_exchange[k] = -p.sum()
    return {
        k: s[k] for k in ("points", "volume", "solid", "capacity", "mix", "x_edges", "y_edges")
    } | dict(
        time=time,
        temperature_k=T,
        source_w=source,
        wall_w=wall,
        stock_exchange_w=stock_exchange,
        local_residual_w=residual,
    )


def audit(c, r):
    s = setup(c)
    for k in ("points", "volume", "solid", "capacity", "mix", "x_edges", "y_edges"):
        if not np.array_equal(s[k], r[k]):
            raise ValueError(f"Thermal archive geometry/properties {k} mismatch")
    time = np.linspace(0, c.duration_s, c.steps + 1)
    if not np.array_equal(time, r["time"]):
        raise ValueError("Thermal archive time mismatch")
    U = r["temperature_k"]
    if U.shape != (len(time), len(s["points"])) or not np.all(np.isfinite(U)):
        raise ValueError("Invalid native temperature history")
    dt = c.duration_s / c.steps
    source = (
        np.zeros(c.steps)
        if c.control == "diffusion"
        else c.heat_power_w * (time[:-1] + dt / 2 < 2 * c.duration_s / 3)
    )
    local = []
    wall = []
    stock = []
    stock_wall = []
    local_scale = []
    for k, u in enumerate(U[1:]):
        f, p, q = exchanges(u, s)
        local.append(
            np.max(abs(s["capacity"] * (u - U[k]) / dt + s["L"] @ u + f - source[k] * s["weights"]))
        )
        wall.append(q.sum())
        stock.append(-p.sum())
        stock_wall.append(q[s["solid"]].sum())
        local_scale.append(max(np.max(abs(s["L"] @ u)), np.max(abs(f)), 1.0))
    for key, val in (
        ("source_w", source),
        ("wall_w", wall),
        ("stock_exchange_w", stock),
        ("local_residual_w", local),
    ):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Thermal archive {key} mismatch")
    stored = (U - U[0]) @ s["capacity"]
    expected = np.r_[0, np.cumsum((source - np.array(wall)) * dt)]
    scale = max(
        np.max(np.sum(abs(U - U[0]) * s["capacity"], axis=1)),
        np.sum(abs(source) * dt),
        np.sum(np.abs(wall)) * dt,
        1.0,
    )
    solid = s["solid"]
    stock_mean = np.average(U[:, solid], axis=1, weights=s["capacity"][solid])
    gas_mean = np.average(U[:, ~solid], axis=1, weights=s["capacity"][~solid])
    stock_stored = (U[:, solid] - U[0, solid]) @ s["capacity"][solid]
    stock_expected = np.r_[0, np.cumsum((np.array(stock) - np.array(stock_wall)) * dt)]
    stock_scale = max(
        np.max(abs(stock_stored)), np.sum(np.abs(stock)) * dt, np.sum(np.abs(stock_wall)) * dt, 1.0
    )
    initial = (
        650 + 20 * np.cos(np.pi * s["points"][:, 0] / c.length_m)
        if c.control == "diffusion"
        else np.full(len(s["points"]), 650.0)
    )
    if not np.array_equal(U[0], initial):
        raise ValueError("Thermal initial condition mismatch")
    out = {
        "volume_flux_max": float(np.max(abs(s["mix"]))),
        "energy_relative": float(np.max(abs(stored - expected)) / scale),
        "energy_absolute_j": float(np.max(abs(stored - expected))),
        "stock_energy_relative": float(np.max(abs(stock_stored - stock_expected)) / stock_scale)
        if c.control != "diffusion"
        else 0.0,
        "local_relative": float(
            max(local) / max(c.heat_power_w, np.max(np.abs(wall)), max(local_scale), 1.0)
        ),
        "min_temperature_k": float(U.min()),
        "max_temperature_k": float(U.max()),
        "peak_gas_mean_k": float(gas_mean.max()),
        "peak_gas_cell_k": float(U[:, ~solid].max()),
        "peak_stock_mean_k": float(stock_mean.max()),
        "final_stock_mean_k": float(stock_mean[-1]),
        "final_gas_mean_k": float(gas_mean[-1]),
        "net_wall_j": float(np.sum(wall) * dt),
        "stock_exchange_j": float(np.sum(stock) * dt),
        "heat_input_j": float(np.sum(source) * dt),
        "stored_final_j": float(stored[-1]),
    }
    if c.control == "diffusion":
        exact = (
            20
            * np.cos(np.pi * s["points"][:, 0] / c.length_m)
            * np.exp(-0.005 * (np.pi / c.length_m) ** 2 * c.duration_s)
        )
        out["analytic_l2"] = float(np.linalg.norm(U[-1] - 650 - exact) / np.linalg.norm(exact))
    return out
