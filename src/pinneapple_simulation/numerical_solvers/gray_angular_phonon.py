"""Gray angular RTA phonon transport on a dielectric slab.

Directional temperature-like perturbations are linearized energy densities:
E_j = Cv * w_j * psi_j. Scattering relaxes toward the local weighted mean,
conserving energy; gray vg/tau/Cv constant. Black thermal reservoirs prescribe
incoming populations, not all directional temperatures at a wall.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class GrayPhononSlab:
    length_m: float = 1e-7
    group_velocity_m_s: float = 3000.0
    heat_capacity_j_m3k: float = 1.7e6
    knudsen: float = 0.45
    mean_temperature_k: float = 300.0
    delta_temperature_k: float = 20.0
    flight_time: float = 5.0
    nx: int = 64
    angles: int = 8
    reports: int = 12
    max_step_flights: float = 0.02
    scattering: bool = True

    def validate(self):
        a = np.array(
            [
                self.length_m,
                self.group_velocity_m_s,
                self.heat_capacity_j_m3k,
                self.knudsen,
                self.mean_temperature_k,
                self.delta_temperature_k,
                self.flight_time,
                self.max_step_flights,
            ]
        )
        if (
            not np.isfinite(a).all()
            or min(a[:5]) <= 0
            or min(a[6:]) <= 0
            or not 0 <= self.delta_temperature_k <= 0.2 * self.mean_temperature_k
            or self.nx < 8
            or self.angles < 2
            or self.angles % 2
            or self.reports < 1
        ):
            raise ValueError("Unsupported gray linearized solid slab")


def quadrature(c):
    mu, w = np.polynomial.legendre.leggauss(c.angles)
    return mu, w / 2


def _minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def faces(q, c, mu):
    # Linear limited reconstruction of outgoing populations. Black incoming
    # populations are explicitly prescribed exactly at the physical faces.
    z = np.concatenate((q[:1], q, q[-1:]), axis=0)
    slopes = _minmod(z[1:-1] - z[:-2], z[2:] - z[1:-1])
    positive = mu > 0
    out = np.empty((len(q) + 1, len(mu)))
    out[1:-1] = np.where(positive, q[:-1] + 0.5 * slopes[:-1], q[1:] - 0.5 * slopes[1:])
    out[0] = np.where(positive, c.delta_temperature_k / 2, q[0] - 0.5 * slopes[0])
    out[-1] = np.where(positive, q[-1] + 0.5 * slopes[-1], -c.delta_temperature_k / 2)
    return out * mu


def collision(q, w, d, kn):
    if d == 0:
        return q.copy()
    mean = q @ w
    return mean[:, None] + (q - mean[:, None]) * np.exp(-d / kn)


def step(q, c, mu, w, dt):
    first = collision(q, w, dt / 2, c.knudsen) if c.scattering else q
    f1 = faces(first, c, mu)
    stage = first - dt * c.nx * np.diff(f1, axis=0)
    f2 = faces(stage, c, mu)
    z = 0.5 * (first + stage - dt * c.nx * np.diff(f2, axis=0))
    nxt = collision(z, w, dt / 2, c.knudsen) if c.scattering else z
    f = 0.5 * (f1 + f2)
    # Dimensionless mean-temperature transport flux, physically multiplied
    # by Cv*vg to obtain W/m2. The exact collision itself has zero mean.
    col = max(np.max(abs((first - q) @ w)), np.max(abs((nxt - z) @ w)))
    return nxt, f[[0, -1]] @ w, float(col)


def solve(c):
    c.validate()
    mu, w = quadrature(c)
    sub = int(
        np.ceil((c.flight_time / c.reports) / min(c.max_step_flights, 0.45 / (c.nx * max(abs(mu)))))
    )
    nt = c.reports * sub
    dt = c.flight_time / nt
    q = np.zeros((c.nx, c.angles))
    hist = [q]
    flux = []
    scatter = []
    for _ in range(nt):
        q, b, col = step(q, c, mu, w, dt)
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite angular population")
        hist.append(q)
        flux.append(b)
        scatter.append(col)
    s = np.arange(nt + 1) * dt
    return dict(
        x_m=(np.arange(c.nx) + 0.5) * c.length_m / c.nx,
        t_s=s * c.length_m / c.group_velocity_m_s,
        flight_axis=s,
        mu=mu,
        weight=w,
        angular_temperature_deviation_k=np.array(hist),
        wall_flux_w_m2=np.array(flux) * c.heat_capacity_j_m3k * c.group_velocity_m_s,
        collision_mean_error_k=np.array(scatter),
        report_indices=np.arange(c.reports + 1) * sub,
    )


def audit(c, r):
    c.validate()
    mu, w = quadrature(c)
    q = r["angular_temperature_deviation_k"]
    nt = len(q) - 1
    if nt < c.reports or nt % c.reports:
        raise ValueError("Invalid time step count")
    dt = c.flight_time / nt
    s = np.arange(nt + 1) * dt
    if (
        q.shape != (nt + 1, c.nx, c.angles)
        or not np.isfinite(q).all()
        or not np.array_equal(mu, r["mu"])
        or not np.array_equal(w, r["weight"])
        or not np.array_equal(s, r["flight_axis"])
        or not np.array_equal(r["t_s"], s * c.length_m / c.group_velocity_m_s)
        or not np.array_equal(r["x_m"], (np.arange(c.nx) + 0.5) * c.length_m / c.nx)
        or not np.array_equal(q[0], np.zeros_like(q[0]))
        or not np.array_equal(r["report_indices"], np.arange(c.reports + 1) * (nt // c.reports))
    ):
        raise ValueError("Invalid angular slab archive")
    scale = max(c.delta_temperature_k, 1.0)
    qscale = c.heat_capacity_j_m3k * c.group_velocity_m_s
    rec = 0.0
    col = 0.0
    for j in range(nt):
        u, b, err = step(q[j], c, mu, w, dt)
        rec = max(rec, float(np.max(abs(u - q[j + 1])) / scale))
        col = max(col, float(err / scale))
        if not np.allclose(
            b * qscale, r["wall_flux_w_m2"][j], rtol=1e-11, atol=qscale * 1e-12
        ) or not np.isclose(err, r["collision_mean_error_k"][j], rtol=1e-9, atol=1e-13):
            raise ValueError("Native wall flux or collision archive mismatch")
    mean = q @ w
    store = c.heat_capacity_j_m3k * c.length_m * mean.mean(axis=1)
    dt_s = dt * c.length_m / c.group_velocity_m_s
    exchange = dt_s * (r["wall_flux_w_m2"][:, 0] - r["wall_flux_w_m2"][:, 1])
    energy_scale = max(c.heat_capacity_j_m3k * c.length_m * scale, 1e-15)
    # Independent inventory and wall exchange. Opposite walls and centered
    # initial state have symmetry and zero net total heating (nonzero through-flow).
    flux = q @ (w * mu) * qscale
    return {
        "recurrence_relative": rec,
        "collision_relative": col,
        "energy_step_relative": float(np.max(abs(np.diff(store) - exchange)) / energy_scale),
        "energy_global_relative": float(
            np.max(abs(store[1:] - store[0] - np.cumsum(exchange))) / energy_scale
        ),
        "bound_violation_scaled": float(
            max(0.0, np.max(abs(q)) - c.delta_temperature_k / 2) / scale
        ),
        "antisymmetry_relative": float(np.max(abs(q + q[:, ::-1, ::-1])) / scale),
        "cfl": float(dt * c.nx * max(abs(mu))),
        "heat_flux_final_mean_w_m2": float(flux[-1].mean()),
        "heat_flux_final_range_w_m2": float(np.ptp(flux[-1])),
        "temperature_min_k": float(c.mean_temperature_k + mean.min()),
        "temperature_max_k": float(c.mean_temperature_k + mean.max()),
        "wall_hot_integrated_j_m2": float(dt_s * r["wall_flux_w_m2"][:, 0].sum()),
        "wall_cold_integrated_j_m2": float(dt_s * r["wall_flux_w_m2"][:, 1].sum()),
        "steps": nt,
        "tau_s": c.knudsen * c.length_m / c.group_velocity_m_s,
    }


def ballistic_exact(c, r):
    """Independent collisionless flight exact cell-average population.

    The initial uniform perturbation is zero. A black incoming population
    enters each cell only after the characteristic reaches that cell.
    """
    if c.scattering:
        raise ValueError("Requires collisionless control")
    mu, w = quadrature(c)
    x = np.arange(c.nx) / c.nx
    t = r["flight_axis"][-1]
    reach = np.abs(mu) * t
    travelled = np.clip(
        c.nx
        * (reach[None, :] - np.where(mu[None, :] > 0, x[:, None], (1 - x - 1 / c.nx)[:, None])),
        0,
        1,
    )
    exact = travelled * np.sign(mu)[None, :] * c.delta_temperature_k / 2
    val = r["angular_temperature_deviation_k"][-1]
    return {
        "angular_relative_l2": float(
            np.linalg.norm(val - exact) / max(np.linalg.norm(exact), 1e-30)
        ),
        "mean_relative_l2": float(
            np.linalg.norm((val - exact) @ w) / max(np.linalg.norm(exact @ w), 1e-30)
        ),
    }


def steady_characteristics(c):
    """Independent stationary discrete-ordinate step-characteristic solver.

    Piecewise constant local equilibrium in each cell. Exact exponential
    forward characteristics and their cell averages; sparse coupled angular
    equations. Not an extrapolation of the transient finite-volume solver.
    """
    c.validate()
    if not c.scattering:
        raise ValueError("Use ballistic analytic for no scattering")
    mu, w = quadrature(c)
    n = c.nx
    na = c.angles
    total = n * na
    rows = []
    cols = []
    vals = []
    b = np.zeros(2 * total)

    def put(row, col, v):
        rows.append(row)
        cols.append(col)
        vals.append(v)

    for i in range(n):
        for j, m in enumerate(mu):
            idx = i * na + j
            optical = 1 / (n * c.knudsen * abs(m))
            ee = np.exp(-optical)
            aa = -np.expm1(-optical) / optical
            # Mean and outgoing population rows.
            for row, weight in ((idx, aa), (total + idx, ee)):
                put(row, row, 1.0)
                for k, wk in enumerate(w):
                    put(row, i * na + k, -(1 - weight) * wk)
                prev = i - 1 if m > 0 else i + 1
                if 0 <= prev < n:
                    put(row, total + prev * na + j, -weight)
                else:
                    b[row] = weight * np.sign(m) * c.delta_temperature_k / 2
    mat = coo_matrix((vals, (rows, cols)), shape=(2 * total, 2 * total)).tocsr()
    sol = spsolve(mat, b)
    q = sol[:total].reshape(n, na)
    out = sol[total:].reshape(n, na)
    edge = np.empty((n + 1, na))
    edge[1:-1] = np.where(mu > 0, out[:-1], out[1:])
    edge[0] = np.where(mu > 0, c.delta_temperature_k / 2, out[0])
    edge[-1] = np.where(mu > 0, out[-1], -c.delta_temperature_k / 2)
    flux = edge @ (mu * w) * c.heat_capacity_j_m3k * c.group_velocity_m_s
    k = c.heat_capacity_j_m3k * c.group_velocity_m_s * c.length_m * c.knudsen / 3
    fourier = k * c.delta_temperature_k / c.length_m
    return {
        "x_m": (np.arange(n) + 0.5) * c.length_m / n,
        "angular_temperature_deviation_k": q,
        "edge_flux_w_m2": flux,
        "mean_temperature_deviation_k": q @ w,
        "residual_relative": float(np.max(abs(mat @ sol - b)) / max(c.delta_temperature_k, 1.0)),
        "flux_nonuniformity_relative": float(np.ptp(flux) / max(abs(flux.mean()), 1.0)),
        "flux_fourier_ratio": float(flux.mean() / fourier) if fourier > 0 else 0.0,
        "effective_k_w_mk": float(k),
    }
