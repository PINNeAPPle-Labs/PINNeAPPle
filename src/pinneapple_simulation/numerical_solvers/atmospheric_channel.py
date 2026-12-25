"""Local Cartesian nonlinear rotating shallow-water teaching reference.

Single hydrostatic inviscid layer, flat bottom, periodic x, impermeable y.
Not a spherical atmosphere or a climate prediction model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AtmosphericChannel:
    length_m: float = 1.2e6
    width_m: float = 6e5
    depth_m: float = 500.0
    gravity_m_s2: float = 9.81
    coriolis_s: float = 8e-5
    height_amplitude_m: float = 5.0
    end_s: float = 4800.0
    nx: int = 32
    ny: int = 16
    reports: int = 12
    max_dt_s: float = 60.0
    initial: str = "pulse"

    def validate(self):
        vals = np.array(
            [
                self.length_m,
                self.width_m,
                self.depth_m,
                self.gravity_m_s2,
                self.coriolis_s,
                self.height_amplitude_m,
                self.end_s,
                self.max_dt_s,
            ]
        )
        if (
            not np.isfinite(vals).all()
            or min(
                self.length_m,
                self.width_m,
                self.depth_m,
                self.gravity_m_s2,
                self.end_s,
                self.max_dt_s,
            )
            <= 0
            or not 0 <= self.height_amplitude_m <= 0.05 * self.depth_m
            or abs(self.coriolis_s) > 3e-4
            or self.nx < 8
            or self.ny < 4
            or self.reports < 1
            or self.initial not in ("pulse", "travel", "rest", "geostrophic")
            or (self.initial == "travel" and self.coriolis_s != 0)
            or (self.initial == "geostrophic" and self.coriolis_s == 0)
        ):
            raise ValueError("Unsupported local shallow-water configuration")


def coordinates(c):
    return ((np.arange(c.nx) + 0.5) * c.length_m / c.nx, (np.arange(c.ny) + 0.5) * c.width_m / c.ny)


def initial(c):
    x, y = coordinates(c)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    h = np.full_like(xx, c.depth_m)
    u = np.zeros_like(h)
    v = np.zeros_like(h)
    a = c.height_amplitude_m
    if c.initial == "pulse":
        h += a * np.cos(2 * np.pi * xx / c.length_m) * np.cos(np.pi * yy / c.width_m)
    elif c.initial == "travel":
        dh = a * np.cos(2 * np.pi * xx / c.length_m)
        h += dh
        u = np.sqrt(c.gravity_m_s2 / c.depth_m) * dh
    elif c.initial == "geostrophic":
        h += a * (2 * yy / c.width_m - 1)
        u[:] = -c.gravity_m_s2 * 2 * a / (c.coriolis_s * c.width_m)
    return np.stack((h, h * u, h * v), axis=-1)


def _minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def _ghost(q, axis):
    if axis == 0:
        return np.concatenate((q[-2:], q, q[:2]), axis=0)
    lo = q[:, :2][:, ::-1].copy()
    hi = q[:, -2:][:, ::-1].copy()
    lo[..., 2] *= -1
    hi[..., 2] *= -1
    return np.concatenate((lo, q, hi), axis=1)


def _flux(q, axis, g):
    h = q[..., 0]
    v = q[..., axis + 1] / h
    out = q * v[..., None]
    out[..., axis + 1] += 0.5 * g * h * h
    return out, np.abs(v) + np.sqrt(g * h)


def face_flux(q, axis, g):
    z = np.moveaxis(_ghost(q, axis), axis, 0)
    slopes = _minmod(z[1:-1] - z[:-2], z[2:] - z[1:-1])
    left = z[1:-2] + 0.5 * slopes[:-1]
    r = z[2:-1] - 0.5 * slopes[1:]
    if min(left[..., 0].min(), r[..., 0].min()) <= 0:
        raise ValueError("Dry reconstructed state outside wet-layer scope")
    fl, sl = _flux(left, axis, g)
    fr, sr = _flux(r, axis, g)
    flux = 0.5 * (fl + fr) - 0.5 * np.maximum(sl, sr)[..., None] * (r - left)
    return np.moveaxis(flux, 0, axis)


def rhs(q, c):
    fx = face_flux(q, 0, c.gravity_m_s2)
    fy = face_flux(q, 1, c.gravity_m_s2)
    dx, dy = c.length_m / c.nx, c.width_m / c.ny
    force = -dx * np.sum(fy[:, -1] - fy[:, 0], axis=0)
    wall = float(max(np.max(abs(fy[:, 0, 0])), np.max(abs(fy[:, -1, 0]))))
    return -np.diff(fx, axis=0) / dx - np.diff(fy, axis=1) / dy, force, wall


def rotate(q, theta):
    cs, sn = np.cos(theta), np.sin(theta)
    r = q.copy()
    r[..., 1] = cs * q[..., 1] + sn * q[..., 2]
    r[..., 2] = -sn * q[..., 1] + cs * q[..., 2]
    return r


def step(q, c, dt):
    z = rotate(q, 0.5 * dt * c.coriolis_s)
    k, b, w = rhs(z, c)
    stage = z + dt * k
    if stage[..., 0].min() <= 0:
        raise ValueError("Dry stage")
    k2, b2, w2 = rhs(stage, c)
    next_q = rotate(0.5 * (z + stage + dt * k2), 0.5 * dt * c.coriolis_s)
    # Integrate boundary momentum and exact impulses from two rotations.
    area = c.length_m * c.width_m / (c.nx * c.ny)
    boundary = 0.5 * dt * (b + b2)
    impulse = area * np.sum(z - q + next_q - rotate(next_q, -0.5 * dt * c.coriolis_s), axis=(0, 1))
    return next_q, boundary, impulse, max(w, w2)


def energy(q, c):
    # Available potential energy relative to mean reference depth, avoiding
    # cancellation of the large constant background hydrostatic energy.
    return (
        c.length_m
        * c.width_m
        / (c.nx * c.ny)
        * np.sum(
            0.5 * (q[..., 1] ** 2 + q[..., 2] ** 2) / q[..., 0]
            + 0.5 * c.gravity_m_s2 * (q[..., 0] - c.depth_m) ** 2,
            axis=(-2, -1),
        )
    )


def solve(c):
    c.validate()
    q = initial(c)
    x, y = coordinates(c)
    # Each report interval uses a deterministic integer number of substeps;
    # a conservative speed bound is checked again against every actual state.
    speed = 2 * np.sqrt(c.gravity_m_s2 * c.depth_m) + 100
    limit = 0.40 / (speed * (c.nx / c.length_m + c.ny / c.width_m))
    sub = int(np.ceil((c.end_s / c.reports) / min(limit, c.max_dt_s)))
    dt = c.end_s / (c.reports * sub)
    hist = [q]
    boundary = []
    impulse = []
    wall = []
    courant = []
    for _ in range(c.reports * sub):
        cc = dt * np.max(
            (abs(q[..., 1] / q[..., 0]) + np.sqrt(c.gravity_m_s2 * q[..., 0])) * c.nx / c.length_m
            + (abs(q[..., 2] / q[..., 0]) + np.sqrt(c.gravity_m_s2 * q[..., 0])) * c.ny / c.width_m
        )
        if cc > 0.45:
            raise ValueError("Actual CFL outside declared limit")
        q, b, i, w = step(q, c, dt)
        if not np.isfinite(q).all() or q[..., 0].min() <= 0:
            raise ValueError("Nonfinite or dry solution")
        hist.append(q)
        boundary.append(b)
        impulse.append(i)
        wall.append(w)
        courant.append(cc)
    return dict(
        x=x,
        y=y,
        t=np.arange(len(hist)) * dt,
        state=np.array(hist),
        report_indices=np.arange(c.reports + 1) * sub,
        wall_impulse=np.array(boundary),
        coriolis_impulse=np.array(impulse),
        wall_mass_flux=np.array(wall),
        cfl=np.array(courant),
    )


def audit(c, r):
    c.validate()
    q = r["state"]
    t = r["t"]
    x, y = coordinates(c)
    if (
        q.ndim != 4
        or q.shape[1:] != (c.nx, c.ny, 3)
        or len(t) != len(q)
        or not np.isfinite(q).all()
        or q[..., 0].min() <= 0
        or not np.array_equal(x, r["x"])
        or not np.array_equal(y, r["y"])
        or not np.array_equal(initial(c), q[0])
        or t[0] != 0
        or not np.allclose(t[-1], c.end_s)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid channel archive")
    nt = len(q) - 1
    if nt < c.reports:
        raise ValueError("Missing substep history")
    dt = c.end_s / nt
    if not np.array_equal(t, np.arange(nt + 1) * dt):
        raise ValueError("Invalid uniform time axis")
    if nt % c.reports or not np.array_equal(
        r["report_indices"], np.arange(c.reports + 1) * (nt // c.reports)
    ):
        raise ValueError("Invalid report indices")
    area = c.length_m * c.width_m / (c.nx * c.ny)
    sums = area * q.sum(axis=(1, 2))
    mass = sums[:, 0]
    scale = max(area * c.nx * c.ny * c.depth_m * np.sqrt(c.gravity_m_s2 * c.depth_m), 1.0)
    rec = 0.0
    wall_max = 0.0
    cfl_max = 0.0
    ledger = 0.0
    for j in range(nt):
        z, b, i, w = step(q[j], c, dt)
        rec = max(rec, float(np.max(abs(z - q[j + 1])) / max(np.max(abs(z)), 1.0)))
        actual_cfl = dt * np.max(
            (abs(q[j, ..., 1] / q[j, ..., 0]) + np.sqrt(c.gravity_m_s2 * q[j, ..., 0]))
            * c.nx
            / c.length_m
            + (abs(q[j, ..., 2] / q[j, ..., 0]) + np.sqrt(c.gravity_m_s2 * q[j, ..., 0]))
            * c.ny
            / c.width_m
        )
        if not np.allclose(
            [w, actual_cfl], [r["wall_mass_flux"][j], r["cfl"][j]], rtol=1e-10, atol=1e-12
        ):
            raise ValueError("CFL/wall ledger mismatch")
        if not np.allclose(b, r["wall_impulse"][j], rtol=1e-9, atol=1e-3) or not np.allclose(
            i, r["coriolis_impulse"][j], rtol=1e-9, atol=1e-3
        ):
            raise ValueError("Impulse archive mismatch")
        ledger = max(ledger, float(np.max(abs(sums[j + 1] - sums[j] - b - i)) / scale))
        wall_max = max(wall_max, w)
        cfl_max = max(cfl_max, float(actual_cfl))
    e = energy(q, c)
    return {
        "mass_relative": float(np.max(abs(mass - mass[0])) / mass[0]),
        "momentum_step_relative": ledger,
        "recurrence_relative": rec,
        "wall_mass_flux_max": wall_max,
        "cfl_max": cfl_max,
        "energy_growth_relative": float(max(0.0, np.max(e - e[0])) / max(e[0], 1.0)),
        "energy_retained_fraction": float(e[-1] / max(e[0], 1.0)),
        "height_min_m": float(q[..., 0].min()),
        "height_max_m": float(q[..., 0].max()),
        "steps": nt,
    }


def analytical_control(c, r):
    """Independent rest/geostrophic steady or linear long-wave reference.

    The traveling solution is exact for linearized f=0 equations, not for
    nonlinear finite-amplitude equations. Use vanishing amplitude.
    """
    if c.initial in ("rest", "geostrophic"):
        exact = initial(c)
    elif c.initial == "travel":
        x, y = coordinates(c)
        dh = c.height_amplitude_m * np.cos(
            2 * np.pi * (x[:, None] - np.sqrt(c.gravity_m_s2 * c.depth_m) * c.end_s) / c.length_m
        )
        h = np.broadcast_to(c.depth_m + dh, (c.nx, c.ny))
        u = np.broadcast_to(np.sqrt(c.gravity_m_s2 / c.depth_m) * dh, h.shape)
        exact = np.stack((h, h * u, np.zeros_like(h)), axis=-1)
    else:
        raise ValueError("No analytical control for general pulse")
    val = r["state"][-1]
    hd = max(c.height_amplitude_m, 1e-12)
    vel = max(
        np.sqrt(c.gravity_m_s2 / c.depth_m) * hd,
        float(np.max(abs(exact[..., 1:] / exact[..., 0, None]))),
        1e-12,
    )
    return {
        "height_error_scaled": float(np.sqrt(np.mean((val[..., 0] - exact[..., 0]) ** 2)) / hd),
        "velocity_error_scaled": float(
            np.sqrt(
                np.mean(
                    (val[..., 1:] / val[..., 0, None] - exact[..., 1:] / exact[..., 0, None]) ** 2
                )
            )
            / vel
        ),
    }
