"""Transient pressure-driven rectangular duct, actual 3D staggered Stokes.

Implicit midpoint with face dual masses and pressure traction at open
normal faces, no-slip on stationary side walls. Incompressible linear
unsteady Stokes (creeping-flow envelope), initially at rest, two
piecewise pressure levels then shutdown. Not the original developing
product-parabolic inlet/steady Navier-Stokes problem or legacy dp/dn=0.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .civil_stationary_flow_distributor import (
    FlowDistributorConfig,
    _assemble,
    _cell_velocity,
)

LIMITATIONS = (
    "Civil stationary rectangular duct, transient pressure-traction Stokes "
    "startup, step-down and shutdown, constant properties, no-slip walls. "
    "Full 3D numerical staggered field; exact developed solution for uniform "
    "pressure drive. Distinct from legacy developing-inlet steady NS and "
    "dp/dn=0 conditions; no high-Re, turbulence or empirical qualification."
)


@dataclass(frozen=True)
class TransientDuctConfig:
    length_m: float = 0.12
    height_m: float = 0.08
    width_m: float = 0.09
    viscosity_pa_s: float = 2.0
    density_kg_m3: float = 1000.0
    inlet_pressure_pa: float = 0.005
    duration_s: float = 1.2
    step_fraction: float = 0.55
    nx: int = 12
    ny: int = 12
    nz: int = 8
    n_steps: int = 32

    def base(self):
        return FlowDistributorConfig(
            length_m=self.length_m,
            height_m=self.height_m,
            width_m=self.width_m,
            viscosity_pa_s=self.viscosity_pa_s,
            density_kg_m3=self.density_kg_m3,
            inlet_pressure_pa=self.inlet_pressure_pa,
            upper_outlet_fraction=0.0,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            divider=False,
        )

    def validate(self):
        self.base().validate()
        if not np.isfinite(self.duration_s) or not 0.1 <= self.duration_s <= 5:
            raise ValueError("Finite laboratory transient duration required")
        if not np.isfinite(self.step_fraction) or not 0 < self.step_fraction <= 1:
            raise ValueError("Passive pressure step fraction required")
        if type(self.n_steps) is not int or not 8 <= self.n_steps <= 1024 or self.n_steps % 4:
            raise ValueError("Event-aligned multiple-of-four time mesh required")


def schedule(c):
    c.validate()
    t = np.linspace(0, c.duration_s, c.n_steps + 1)
    levels = np.zeros(c.n_steps)
    levels[: c.n_steps // 4] = 1.0
    levels[c.n_steps // 4 : c.n_steps // 2] = c.step_fraction
    return t, levels


def operators(c):
    c.validate()
    h, fluid, maps, K, D, rhs, boundary = _assemble(c.base())
    mass = np.ones(K.shape[0])
    # Normal reservoir faces have half a staggered control volume.
    for end in (0, -1):
        ids = maps[0][end]
        mass[ids[ids >= 0]] = 0.5
    return h, fluid, maps, K, D, rhs, boundary, mass


def solve(c=TransientDuctConfig()):
    t, levels = schedule(c)
    h, fluid, maps, K, D, rhs, _, mass = operators(c)
    dt = (t[1] - t[0]) * c.viscosity_pa_s / (c.density_kg_m3 * c.length_m**2)
    M = sparse.diags(mass / dt)
    A = sparse.bmat([[M + K * 0.5, -D.T], [-D, None]], format="csc")
    fac = splu(A)
    B = M - K * 0.5
    u = np.zeros(K.shape[0])
    states = [u.copy()]
    p = []
    for level in levels:
        sol = fac.solve(np.r_[B @ u + level * rhs, np.zeros(D.shape[0])])
        if not np.isfinite(sol).all():
            raise RuntimeError("Nonfinite transient Stokes state")
        u = sol[: K.shape[0]]
        p.append(sol[K.shape[0] :].reshape(fluid.shape))
        states.append(u.copy())
    U = np.asarray(states)
    faces = []
    for ids in maps:
        shape = (len(t), *ids.shape)
        f = np.zeros(shape)
        active = ids >= 0
        f[:, active] = U[:, ids[active]]
        faces.append(f)
    v = np.asarray([_cell_velocity([f[k] for f in faces]) for k in range(len(t))])
    q = np.stack(
        np.meshgrid(
            *[(np.arange(n) + 0.5) * s for n, s in zip(fluid.shape, h, strict=True)], indexing="ij"
        ),
        axis=-1,
    )
    return {
        "time_s": t,
        "pressure_level_mid": levels,
        "coordinates_dimensionless": q,
        "velocity_dimensionless": v,
        "pressure_mid_dimensionless": np.asarray(p),
        "face_x": faces[0],
        "face_y": faces[1],
        "face_z": faces[2],
    }


def exact_transient(c, *, modes=61):
    """Independent developed rectangular pressure-driven Fourier solution.

    Axial velocity sine expansion solves scalar heat equation with
    piecewise-constant pressure gradient; uniform axial direction.
    Returns velocity on cross-section cell centres and exact integrated flow.
    """
    t, levels = schedule(c)
    n = np.arange(1, modes + 1, 2, dtype=float)
    mm, nn = np.meshgrid(n, n, indexing="ij")
    nu = c.viscosity_pa_s / c.density_kg_m3
    lam = nu * ((np.pi * mm / c.height_m) ** 2 + (np.pi * nn / c.width_m) ** 2)
    src = c.inlet_pressure_pa / (c.density_kg_m3 * c.length_m) * 16 / (np.pi**2 * mm * nn)
    y = (np.arange(c.ny) + 0.5) * c.height_m / c.ny
    z = (np.arange(c.nz) + 0.5) * c.width_m / c.nz
    sy = np.sin(np.pi * y[:, None] * n[None, :] / c.height_m)
    sz = np.sin(np.pi * z[:, None] * n[None, :] / c.width_m)
    a = np.zeros_like(lam)
    v = [np.zeros((c.ny, c.nz))]
    flows = [0.0]
    weight = 4 * c.height_m * c.width_m / (np.pi**2 * mm * nn)
    for dt, level in zip(np.diff(t), levels, strict=True):
        decay = np.exp(-lam * dt)
        a = decay * a + level * src * (-np.expm1(-lam * dt)) / lam
        v.append(sy @ a @ sz.T)
        flows.append(float(np.sum(weight * a)))
    return np.asarray(v), np.asarray(flows)


def audit(c, r):
    t, levels = schedule(c)
    h, fluid, maps, K, D, rhs, boundary, mass = operators(c)
    if not np.array_equal(r["time_s"], t) or not np.array_equal(r["pressure_level_mid"], levels):
        raise ValueError("Native event/time schedule mismatch")
    q = np.stack(
        np.meshgrid(
            *[(np.arange(n) + 0.5) * s for n, s in zip(fluid.shape, h, strict=True)], indexing="ij"
        ),
        axis=-1,
    )
    if not np.array_equal(r["coordinates_dimensionless"], q):
        raise ValueError("Native mesh mismatch")
    p = np.asarray(r["pressure_mid_dimensionless"])
    v = np.asarray(r["velocity_dimensionless"])
    if (
        p.shape != (c.n_steps, *fluid.shape)
        or v.shape != (len(t), *fluid.shape, 3)
        or not np.isfinite(p).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid native velocity/pressure array")
    U = np.empty((len(t), K.shape[0]))
    faces = []
    bc = 0.0
    for ids, key in zip(maps, ("face_x", "face_y", "face_z"), strict=True):
        f = np.asarray(r[key])
        if f.shape != (len(t), *ids.shape) or not np.isfinite(f).all():
            raise ValueError("Invalid face array")
        active = ids >= 0
        U[:, ids[active]] = f[:, active]
        if np.any(~active):
            bc = max(bc, float(np.max(abs(f[:, ~active]))))
        faces.append(f)
    if np.any(U[0] != 0):
        raise ValueError("Rest initial condition mismatch")
    mid = 0.5 * (U[:-1] + U[1:])
    dt = np.diff(t) * c.viscosity_pa_s / (c.density_kg_m3 * c.length_m**2)
    inertia = np.diff(U, axis=0) * mass[None, :] / dt[:, None]
    visc = (K @ mid.T).T
    press = (D.T @ p.reshape(c.n_steps, -1).T).T
    driving = levels[:, None] * rhs[None, :]
    closure = float(
        np.linalg.norm(inertia + visc - press - driving)
        / max(
            np.linalg.norm(inertia),
            np.linalg.norm(visc),
            np.linalg.norm(press),
            np.linalg.norm(driving),
            1e-30,
        )
    )
    direct_div = sum(np.diff(f, axis=d + 1) / h[d] for d, f in enumerate(faces))
    replay = max(
        float(np.max(abs(_cell_velocity([f[k] for f in faces]) - v[k]))) for k in range(len(t))
    )
    off = K - sparse.diags(K.diagonal())
    pair = sparse.triu(off, k=1).tocoo()
    bi = boundary[:, 0].astype(int)
    diss_rate = np.sum(
        -pair.data[None, :] * (mid[:, pair.row] - mid[:, pair.col]) ** 2, axis=1
    ) + np.sum(boundary[:, 1][None, :] * mid[:, bi] ** 2, axis=1)
    energy = 0.5 * np.sum(mass[None, :] * U * U, axis=1)
    qscale = c.inlet_pressure_pa * c.length_m**3 / c.viscosity_pa_s
    inlet = faces[0][:, 0].sum(axis=(1, 2)) * h[1] * h[2] * qscale
    outlet = faces[0][:, -1].sum(axis=(1, 2)) * h[1] * h[2] * qscale
    escale = (
        c.density_kg_m3 * (c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s) ** 2 * c.length_m**3
    )
    vol = float(np.prod(h))
    E = energy * vol * escale
    diss = diss_rate * dt * vol * escale
    drive = 0.5 * (inlet[:-1] + inlet[1:]) * levels * c.inlet_pressure_pa * np.diff(t)
    en_scale = max(np.max(E), np.sum(abs(drive)), 1e-30)
    en_rel = float(np.max(abs(np.diff(E) + diss - drive)) / en_scale)
    global_energy = float(abs(E[-1] - E[0] + np.sum(diss) - np.sum(drive)) / en_scale)
    exact, flow_exact = exact_transient(c, modes=61)
    exact2, flow2 = exact_transient(c, modes=101)
    vel_scale = c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s
    axial = v[..., 0] * vel_scale
    ref = np.broadcast_to(exact[:, None, :, :], axial.shape)
    field_err = float(np.linalg.norm(axial - ref) / max(np.linalg.norm(ref), 1e-30))
    flow_err = float(np.linalg.norm(inlet - flow_exact) / max(np.linalg.norm(flow_exact), 1e-30))
    return {
        "cells": int(fluid.size),
        "free_face_dofs": int(K.shape[0]),
        "steps": c.n_steps,
        "momentum_relative": closure,
        "continuity_max": float(np.max(abs(direct_div))),
        "wall_face_error": bc,
        "cell_replay_error": replay,
        "global_flux_relative": float(np.max(abs(inlet - outlet)) / max(np.max(abs(inlet)), 1e-30)),
        "energy_step_relative": en_rel,
        "energy_global_relative": global_energy,
        "pressure_work_j": float(np.sum(drive)),
        "viscous_dissipation_j": float(np.sum(diss)),
        "final_kinetic_j": float(E[-1]),
        "peak_flow_m3_s": float(np.max(inlet)),
        "final_flow_m3_s": float(inlet[-1]),
        "peak_speed_m_s": float(np.max(np.linalg.norm(v, axis=-1)) * vel_scale),
        "axial_developed_difference": float(np.max(np.ptp(v[..., 0], axis=1))),
        "transverse_velocity_max": float(np.max(abs(v[..., 1:]))),
        "exact_velocity_l2": field_err,
        "exact_flow_l2": flow_err,
        "exact_series_check": float(
            max(
                np.linalg.norm(exact - exact2) / max(np.linalg.norm(exact2), 1e-30),
                np.linalg.norm(flow_exact - flow2) / max(np.linalg.norm(flow2), 1e-30),
            )
        ),
    }
