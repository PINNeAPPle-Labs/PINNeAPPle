"""Didactic low-voltage differential scalar dielectric layers, normalized domain.

Cell-centred 2D FV on an unfitted interface with exact series face resistance.
No real capacitor/device dimensions, RF/pulses, high voltage, breakdown,
energy storage, physical capacitance or scoped equipment optimization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Classroom static scalar differential dielectric exercise, voltage <=1 V and normalized geometry; "
    "linear isotropic relative permittivity, exact interface series resistance. Manufactured mathematical "
    "forcing optional, not applied charge/device data. No physical capacitance or storage, RF/pulse, "
    "high voltage, breakdown or equipment optimization. Existing differential/integral APIs unchanged."
)


@dataclass(frozen=True)
class DielectricConfig:
    length: float = 1.0
    width: float = 0.75
    interface_fraction: float = 0.43
    eps_left: float = 2.0
    eps_right: float = 4.0
    voltage_v: float = 0.8
    perturbation: float = 0.06
    nx: int = 24
    ny: int = 18

    def validate(self):
        v = [
            self.length,
            self.width,
            self.interface_fraction,
            self.eps_left,
            self.eps_right,
            self.voltage_v,
            self.perturbation,
        ]
        if (
            not np.all(np.isfinite(v))
            or min(self.length, self.width) <= 0
            or not 0.2 <= self.interface_fraction <= 0.8
            or not 1 <= self.eps_left <= 8
            or not 1 <= self.eps_right <= 8
            or not 0 < self.voltage_v <= 1
            or not 0 <= self.perturbation <= 0.1
        ):
            raise ValueError("Outside normalized classroom static dielectric scope")
        if any(not isinstance(n, int) or not 4 <= n <= 160 for n in (self.nx, self.ny)):
            raise ValueError("Invalid mesh")


def resistance(c, x):
    a = c.length * c.interface_fraction
    return np.minimum(x, a) / c.eps_left + np.maximum(0, np.asarray(x) - a) / c.eps_right


def exact(c, p):
    x, y = np.moveaxis(np.asarray(p), -1, 0)
    rt = resistance(c, c.length)
    R = resistance(c, x) / rt
    u = c.voltage_v * (R + c.perturbation * np.sin(np.pi * R) * np.cos(np.pi * y / c.width))
    Fx = (
        -c.voltage_v
        / rt
        * (1 + c.perturbation * np.pi * np.cos(np.pi * R) * np.cos(np.pi * y / c.width))
    )
    return u, Fx


def mesh(c):
    c.validate()
    xe = np.linspace(0, c.length, c.nx + 1)
    ye = np.linspace(0, c.width, c.ny + 1)
    x = (xe[:-1] + xe[1:]) / 2
    y = (ye[:-1] + ye[1:]) / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    q = np.stack((X, Y), axis=-1)
    dx = xe[1]
    dy = ye[1]
    a = c.length * c.interface_fraction
    left = np.clip(a - xe[:-1], 0, dx)
    E = (left * c.eps_left + (dx - left) * c.eps_right) / dx
    Gx = np.repeat((dy / np.diff(resistance(c, np.r_[0, x, c.length])))[:, None], c.ny, axis=1)
    Gy = np.zeros((c.nx, c.ny + 1))
    Gy[:, 1:-1] = E[:, None] * dx / dy
    # Exact integrated manufactured scalar load, with each cell split at interface.
    rt = resistance(c, c.length)
    ky = np.pi / c.width
    sy = np.diff(np.sin(ky * ye)) / ky
    sx = np.zeros(c.nx)
    for i, (lo, hi) in enumerate(zip(xe[:-1], xe[1:], strict=True)):
        for lo_part, h, e in ((lo, min(hi, a), c.eps_left), (max(lo, a), hi, c.eps_right)):
            if h <= lo_part:
                continue
            integ = (
                e
                * rt
                / np.pi
                * (
                    np.cos(np.pi * resistance(c, lo_part) / rt)
                    - np.cos(np.pi * resistance(c, h) / rt)
                )
            )
            sx[i] += integ * (np.pi**2 / (e * rt**2) + e * ky**2)
    source = c.voltage_v * c.perturbation * sx[:, None] * sy[None, :]
    return xe, ye, q, Gx, Gy, source, E


def flux(c, u, Gx, Gy):
    fx = np.empty_like(Gx)
    fy = np.zeros_like(Gy)
    fx[1:-1] = Gx[1:-1] * (u[:-1] - u[1:])
    fx[0] = -Gx[0] * u[0]
    fx[-1] = Gx[-1] * (u[-1] - c.voltage_v)
    fy[:, 1:-1] = Gy[:, 1:-1] * (u[:, :-1] - u[:, 1:])
    return fx, fy


def solve(c):
    xe, ye, q, Gx, Gy, s, eps = mesh(c)
    N = s.shape
    ids = np.arange(s.size).reshape(N)
    diag = np.zeros(N)
    b = s.copy()
    rows = []
    cols = []
    vals = []
    for axis, g in enumerate((Gx, Gy)):
        i = np.moveaxis(ids, axis, 0)
        d = np.moveaxis(diag, axis, 0)
        gg = np.moveaxis(g, axis, 0)
        d[:-1] += gg[1:-1]
        d[1:] += gg[1:-1]
        rows.extend([i[:-1].ravel(), i[1:].ravel()])
        cols.extend([i[1:].ravel(), i[:-1].ravel()])
        vals.extend([-gg[1:-1].ravel()] * 2)
        if axis == 0:
            d[0] += gg[0]
            d[-1] += gg[-1]
            b[-1] += gg[-1] * c.voltage_v
    rows.append(ids.ravel())
    cols.append(ids.ravel())
    vals.append(diag.ravel())
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(s.size, s.size)
    ).tocsr()
    u = spsolve(A, b.ravel()).reshape(N)
    fx, fy = flux(c, u, Gx, Gy)
    return dict(
        x_edges=xe,
        y_edges=ye,
        query=q,
        eps_cell=eps,
        conductance_x=Gx,
        conductance_y=Gy,
        integrated_source=s,
        potential_v=u,
        flux_x=fx,
        flux_y=fy,
    )


def ledger(c, u):
    xe, ye, q, Gx, Gy, s, eps = mesh(c)
    if u.shape != s.shape or not np.all(np.isfinite(u)):
        raise ValueError("Invalid native potential")
    fx, fy = flux(c, u, Gx, Gy)
    div = np.diff(fx, axis=0) + np.diff(fy, axis=1)
    norm = max(np.sum(abs(fx[[0, -1]])) + np.sum(abs(s)), 1e-30)
    work = float(np.sum(u * s) - c.voltage_v * np.sum(fx[-1]))
    quadratic = float(
        np.sum(fx**2 / Gx) + np.sum(np.divide(fy**2, Gy, out=np.zeros_like(fy), where=Gy > 0))
    )
    exact_u, _ = exact(c, q)
    # Independent exact normal generalized scalar flux at the actual interface.
    x = q[:, 0, 0]
    j = int(np.searchsorted(x, c.interface_fraction * c.length))
    if not 0 < j < c.nx:
        raise ValueError("Interface outside inner cell links")
    y = q[0, :, 1]
    P = np.column_stack((np.full_like(y, c.length * c.interface_fraction), y))
    _, F = exact(c, P)
    link = fx[j] / ye[1]
    return {
        "local_flux_relative": float(np.sum(abs(div - s)) / norm),
        "global_flux_relative": float(abs(np.sum(fx[-1]) - np.sum(fx[0]) - np.sum(s)) / norm),
        "side_flux_relative": float(np.sum(abs(fy[:, [0, -1]])) / norm),
        "quadratic_identity_relative": abs(work - quadratic)
        / max(abs(work), abs(quadratic), 1e-30),
        "voltage_range_excess_scaled": float(
            max(0, -np.min(u), np.max(u) - c.voltage_v) / c.voltage_v
        ),
        "analytic_potential_relative_l2": float(
            np.linalg.norm(u - exact_u) / np.linalg.norm(exact_u)
        ),
        "analytic_interface_link_flux_relative_l2": float(
            np.linalg.norm(link - F) / np.linalg.norm(F)
        ),
        "integrated_right_flux": float(np.sum(fx[-1])),
        "normalized_quadratic": quadratic,
        "interface_link_mean": float(np.mean(link)),
        "transverse_flux_density_mean": float(np.mean(abs(fy[:, 1:-1])) / (xe[1])),
    }


def audit(c, r):
    xe, ye, q, Gx, Gy, s, eps = mesh(c)
    for k, a in (
        ("x_edges", xe),
        ("y_edges", ye),
        ("query", q),
        ("eps_cell", eps),
        ("conductance_x", Gx),
        ("conductance_y", Gy),
        ("integrated_source", s),
    ):
        if not np.array_equal(r[k], a):
            raise ValueError("Native geometry/material/source archive mismatch")
    u = r["potential_v"]
    fx, fy = flux(c, u, Gx, Gy)
    d = ledger(c, u)
    d["flux_archive_relative"] = float(
        max(
            np.linalg.norm(r[k] - a) / max(np.linalg.norm(a), 1e-30)
            for k, a in (("flux_x", fx), ("flux_y", fy))
        )
    )
    return d
