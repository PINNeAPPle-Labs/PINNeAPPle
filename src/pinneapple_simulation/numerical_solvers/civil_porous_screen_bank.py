"""Civil stationary low-speed porous ventilation laboratory bank.

Conservative 2D Darcy pressure/face flow on a fully porous stationary
rectangular specimen with lower-permeability fixed screen segments.
No compression, blade/airfoil flow, rotating equipment, propulsion,
performance optimization, turbulence or experimental qualification.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Stationary civilian porous ventilation specimen, incompressible isothermal "
    "Darcy flow in a fully porous domain with prescribed pressure difference. "
    "Not free-flow CFD, compressor cascade, turbomachinery, compression, "
    "performance or experimental qualification."
)


@dataclass(frozen=True)
class PorousScreenConfig:
    length_m: float = 0.6
    height_m: float = 0.24
    depth_m: float = 0.1
    bulk_permeability_m2: float = 1e-9
    screen_permeability_m2: float = 1e-10
    viscosity_pa_s: float = 1.8e-5
    density_kg_m3: float = 1.2
    inlet_gauge_pa: float = 12.0
    nx: int = 24
    ny: int = 12
    layout: str = "segmented"

    def validate(self):
        v = (
            self.length_m,
            self.height_m,
            self.depth_m,
            self.bulk_permeability_m2,
            self.screen_permeability_m2,
            self.viscosity_pa_s,
            self.density_kg_m3,
            self.inlet_gauge_pa,
        )
        if not all(np.isfinite(x) and x > 0 for x in v):
            raise ValueError("Finite positive material, geometry and pressure required")
        if self.inlet_gauge_pa > 50 or self.screen_permeability_m2 > self.bulk_permeability_m2:
            raise ValueError("Passive low-pressure laboratory scope")
        if not 0.02 <= self.screen_permeability_m2 / self.bulk_permeability_m2 <= 1:
            raise ValueError("Permeability contrast outside scope")
        if self.layout not in ("segmented", "layered", "uniform"):
            raise ValueError("Unsupported passive screen layout")
        if (
            type(self.nx) is not int
            or type(self.ny) is not int
            or self.nx < 12
            or self.ny < 6
            or self.nx % 12
            or self.ny % 6
            or self.nx * self.ny > 100000
        ):
            raise ValueError("Mesh must align exactly with screen rectangles")
        # A pre-screen using sqrt(K) as a characteristic scale; not a
        # pore-size measurement or experimentally calibrated Darcy threshold.
        u = self.bulk_permeability_m2 * self.inlet_gauge_pa / (self.viscosity_pa_s * self.length_m)
        if self.density_kg_m3 * u * np.sqrt(self.bulk_permeability_m2) / self.viscosity_pa_s > 0.1:
            raise ValueError("Low pore Reynolds proxy exceeded")


def geometry(c):
    c.validate()
    dx = c.length_m / c.nx
    dy = c.height_m / c.ny
    x = (np.arange(c.nx) + 0.5) * dx
    y = (np.arange(c.ny) + 0.5) * dy
    xx, yy = np.meshgrid(x, y, indexing="ij")
    k = np.full((c.nx, c.ny), c.bulk_permeability_m2)
    if c.layout != "uniform":
        i1 = slice(c.nx // 4, c.nx // 3)
        i2 = slice(2 * c.nx // 3, 3 * c.nx // 4)
        if c.layout == "layered":
            k[i1, :] = c.screen_permeability_m2
            k[i2, :] = c.screen_permeability_m2
        else:
            k[i1, : 4 * c.ny // 6] = c.screen_permeability_m2
            k[i2, 2 * c.ny // 6 :] = c.screen_permeability_m2
    return xx, yy, k


def conductances(c, k):
    dx = c.length_m / c.nx
    dy = c.height_m / c.ny
    gx = np.zeros((c.nx + 1, c.ny))
    gy = np.zeros((c.nx, c.ny + 1))
    gx[1:-1] = dy * c.depth_m / (c.viscosity_pa_s * 0.5 * dx * (1 / k[:-1] + 1 / k[1:]))
    gx[0] = dy * c.depth_m * k[0] / (c.viscosity_pa_s * 0.5 * dx)
    gx[-1] = dy * c.depth_m * k[-1] / (c.viscosity_pa_s * 0.5 * dx)
    gy[:, 1:-1] = dx * c.depth_m / (c.viscosity_pa_s * 0.5 * dy * (1 / k[:, :-1] + 1 / k[:, 1:]))
    return gx, gy


def _flux(c, p, gx, gy):
    qx = np.zeros_like(gx)
    qy = np.zeros_like(gy)
    qx[0] = gx[0] * (c.inlet_gauge_pa - p[0])
    qx[-1] = gx[-1] * p[-1]
    qx[1:-1] = gx[1:-1] * (p[:-1] - p[1:])
    qy[:, 1:-1] = gy[:, 1:-1] * (p[:, :-1] - p[:, 1:])
    return qx, qy


def solve(c=PorousScreenConfig()):
    xx, yy, k = geometry(c)
    gx, gy = conductances(c, k)
    n = c.nx * c.ny
    rows = []
    cols = []
    vals = []
    rhs = np.zeros(n)
    for i, j in np.ndindex(k.shape):
        r = i * c.ny + j
        diag = gx[i, j] + gx[i + 1, j] + gy[i, j] + gy[i, j + 1]
        rows.append(r)
        cols.append(r)
        vals.append(diag)
        for di, dj, g in (
            (-1, 0, gx[i, j]),
            (1, 0, gx[i + 1, j]),
            (0, -1, gy[i, j]),
            (0, 1, gy[i, j + 1]),
        ):
            ii, jj = i + di, j + dj
            if 0 <= ii < c.nx and 0 <= jj < c.ny:
                rows.append(r)
                cols.append(ii * c.ny + jj)
                vals.append(-g)
        if i == 0:
            rhs[r] = gx[0, j] * c.inlet_gauge_pa
    A = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    p = spsolve(A, rhs).reshape(k.shape)
    if not np.isfinite(p).all():
        raise RuntimeError("Invalid pressure solution")
    qx, qy = _flux(c, p, gx, gy)
    dy = c.height_m / c.ny
    dx = c.length_m / c.nx
    u = 0.5 * (qx[1:] + qx[:-1]) / (dy * c.depth_m)
    v = 0.5 * (qy[:, 1:] + qy[:, :-1]) / (dx * c.depth_m)
    return {
        "x_m": xx,
        "y_m": yy,
        "permeability_m2": k,
        "pressure_gauge_pa": p,
        "qx_m3_s": qx,
        "qy_m3_s": qy,
        "u_m_s": u,
        "v_m_s": v,
    }


def series_limit(c):
    """Exact uniform or two full-width planar porous-layer resistance."""
    if c.layout not in ("uniform", "layered"):
        raise ValueError("Series solution cannot represent segmented screens")
    area = c.height_m * c.depth_m
    screen_fraction = 1 / 6 if c.layout == "layered" else 0.0
    resistance = (
        c.viscosity_pa_s
        * c.length_m
        / area
        * (
            (1 - screen_fraction) / c.bulk_permeability_m2
            + screen_fraction / c.screen_permeability_m2
        )
    )
    return c.inlet_gauge_pa / resistance


def audit(c, r):
    xx, yy, k = geometry(c)
    for key, expected in (("x_m", xx), ("y_m", yy), ("permeability_m2", k)):
        if not np.array_equal(r[key], expected):
            raise ValueError("Native geometry/material mismatch")
    p = np.asarray(r["pressure_gauge_pa"])
    qx = np.asarray(r["qx_m3_s"])
    qy = np.asarray(r["qy_m3_s"])
    if p.shape != k.shape or qx.shape != (c.nx + 1, c.ny) or qy.shape != (c.nx, c.ny + 1):
        raise ValueError("Invalid field shape")
    if not all(np.isfinite(f).all() for f in (p, qx, qy, r["u_m_s"], r["v_m_s"])):
        raise ValueError("Nonfinite fields")
    gx, gy = conductances(c, k)
    fx, fy = _flux(c, p, gx, gy)
    qin = float(qx[0].sum())
    qout = float(qx[-1].sum())
    scale = max(abs(qin), 1e-30)
    local = np.diff(qx, axis=0) + np.diff(qy, axis=1)
    continuity = float(np.max(abs(local)) / scale)
    face_rel = float(max(np.max(abs(fx - qx)), np.max(abs(fy - qy))) / scale)
    boundary = float(max(np.max(abs(qy[:, 0])), np.max(abs(qy[:, -1]))) / scale)
    # Independent pressure-work calculation from squared volume flux and
    # conductance; all internal and half-cell boundary resistances included.
    diss = float(np.sum(qx * qx / gx) + np.sum(qy[:, 1:-1] ** 2 / gy[:, 1:-1]))
    work = qin * c.inlet_gauge_pa
    energy = abs(diss - work) / max(abs(work), 1e-30)
    u = 0.5 * (qx[1:] + qx[:-1]) / (c.height_m / c.ny * c.depth_m)
    v = 0.5 * (qy[:, 1:] + qy[:, :-1]) / (c.length_m / c.nx * c.depth_m)
    if r["u_m_s"].shape != k.shape or r["v_m_s"].shape != k.shape:
        raise ValueError("Invalid cell velocity shape")
    replay = float(max(np.max(abs(u - r["u_m_s"])), np.max(abs(v - r["v_m_s"]))))
    speed = np.hypot(u, v)
    pore_re = float(c.density_kg_m3 * np.max(speed * np.sqrt(k)) / c.viscosity_pa_s)
    d = {
        "cells": int(k.size),
        "mass_flow_kg_s": qin * c.density_kg_m3,
        "inlet_volume_m3_s": qin,
        "outlet_volume_m3_s": qout,
        "local_continuity_relative": continuity,
        "global_continuity_relative": abs(qin - qout) / scale,
        "darcy_face_relative": face_rel,
        "sealed_boundary_relative": boundary,
        "work_relative": energy,
        "dissipation_w": diss,
        "boundary_work_w": work,
        "pressure_bound_violation_pa": float(max(0.0, -p.min(), p.max() - c.inlet_gauge_pa)),
        "cell_velocity_replay_m_s": replay,
        "mean_speed_m_s": float(speed.mean()),
        "peak_speed_m_s": float(speed.max()),
        "pore_re_proxy": pore_re,
        "mean_transverse_speed_m_s": float(abs(v).mean()),
    }
    if c.layout in ("uniform", "layered"):
        d["series_limit_relative"] = abs(qin - series_limit(c)) / series_limit(c)
    return d
