"""Quasi-one-dimensional thermal homogeneous gas/liquid flowline reference.

Two non-reacting partial masses, common pressure, velocity and temperature;
ideal gas and stiffened-gas liquid; conservative area-weighted Euler fluxes.
Fluid total energy excludes gravity potential (gravity work is budgeted).
Lumped pipe-wall heat capacity, film coupling and ambient exchange. No
interphase slip, flashing, phase change, hydrate/wax, calibrated PVT or safety
qualification. Reservoir ghosts are numerical boundary models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.80665
LIMITATIONS = (
    "Research quasi-1D homogeneous thermal equilibrium, ideal/stiffened-gas EOS; "
    "no slip, phase change, slug resolution, wax, hydrates, calibrated PVT/friction, "
    "radial temperature gradients, wall axial conduction, or industrial qualification."
)


@dataclass(frozen=True)
class ThermalFlowlineConfig:
    length_m: float = 320.0
    diameter_m: float = 0.18
    diameter_variation: float = 0.18
    incline_sine: float = 0.045
    cells: int = 96
    duration_s: float = 48.0
    snapshots: int = 25
    reference_pressure_pa: float = 5e6
    initial_temperature_k: float = 323.0
    initial_wall_k: float = 300.0
    ambient_k: float = 288.0
    inlet_temperature_pulse_k: float = 13.0
    initial_gas_fraction: float = 0.35
    gas_fraction_pulse: float = 0.12
    initial_velocity_m_s: float = 1.0
    inlet_head_pa: float = 35000.0
    inlet_pulse_pa: float = 25000.0
    outlet_pulse_pa: float = 28000.0
    gas_cv: float = 720.0
    gas_r: float = 300.0
    liquid_cv: float = 1800.0
    liquid_r: float = 560.0
    liquid_pinf_pa: float = 143e6
    darcy_friction: float = 0.024
    wall_thickness_m: float = 0.008
    wall_density: float = 7800.0
    wall_cp: float = 480.0
    inside_h: float = 150.0
    outside_h: float = 20.0
    max_step_s: float = 0.05
    cfl: float = 0.45

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("finite inputs required")
        if type(self.cells) is not int or not 4 <= self.cells <= 2000:
            raise ValueError("invalid cells")
        if type(self.snapshots) is not int or not 2 <= self.snapshots <= 2001:
            raise ValueError("invalid snapshot count")
        positive = (
            "length_m",
            "diameter_m",
            "duration_s",
            "reference_pressure_pa",
            "initial_temperature_k",
            "initial_wall_k",
            "ambient_k",
            "gas_cv",
            "gas_r",
            "liquid_cv",
            "liquid_r",
            "liquid_pinf_pa",
            "wall_thickness_m",
            "wall_density",
            "wall_cp",
            "max_step_s",
        )
        if any(getattr(self, x) <= 0 for x in positive):
            raise ValueError("positive geometry, EOS and thermal inputs required")
        if not 0 <= self.diameter_variation <= 0.35 or abs(self.incline_sine) > 0.2:
            raise ValueError("geometry outside smooth slender-line scope")
        if min(self.inside_h, self.outside_h, self.darcy_friction) < 0 or not 0 < self.cfl <= 0.5:
            raise ValueError("invalid heat, friction or CFL")
        if not (
            0 <= self.initial_gas_fraction <= 1
            and 0 <= self.initial_gas_fraction + self.gas_fraction_pulse <= 1
        ):
            raise ValueError("invalid fraction")
        for p in (
            self.reference_pressure_pa,
            self.reference_pressure_pa + self.inlet_head_pa,
            self.reference_pressure_pa + self.inlet_head_pa + self.inlet_pulse_pa,
            self.reference_pressure_pa + self.outlet_pulse_pa,
        ):
            if not 2e5 <= p <= 2e7:
                raise ValueError("boundary pressure outside declared model domain")
        for t in (
            self.initial_temperature_k,
            self.initial_wall_k,
            self.ambient_k,
            self.initial_temperature_k + self.inlet_temperature_pulse_k,
        ):
            if not 220 <= t <= 500:
                raise ValueError("temperature outside declared model domain")


def conserved(c, p, a, u, T):
    p, a, u, T = np.broadcast_arrays(p, a, u, T)
    if np.any(p <= 0) or np.any((a < 0) | (a > 1)) or np.any(T <= 0):
        raise ValueError("non-admissible primitives")
    mg = a * p / (c.gas_r * T)
    ml = (1 - a) * (p + c.liquid_pinf_pa) / (c.liquid_r * T)
    rho = mg + ml
    E = (mg * c.gas_cv + ml * c.liquid_cv) * T + (1 - a) * c.liquid_pinf_pa + 0.5 * rho * u * u
    return np.stack((mg, ml, rho * u, E), axis=-1)


def primitive(c, U):
    """Exact mixture inversion and equilibrium isentropic acoustic speed.

    For each phase, rho=(p+p_inf)/(R*T), e=cv*T+p_inf/rho.
    Solve volume additivity + caloric storage analytically for pressure.
    Sound speed follows de=-p dv at fixed composition using analytic
    derivatives of v=T*B(p), e=T*D(p). No empirical mixture sound formula.
    """
    mg, ml, mom, total = np.moveaxis(np.asarray(U, float), -1, 0)
    rho = mg + ml
    if not np.isfinite(U).all() or np.any(mg < 0) or np.any(ml < 0) or np.any(rho <= 0):
        raise RuntimeError("non-admissible partial masses")
    u = mom / rho
    e = total - 0.5 * rho * u * u
    C = mg * c.gas_cv + ml * c.liquid_cv
    ag, al = mg * c.gas_r, ml * c.liquid_r
    pi = c.liquid_pinf_pa
    b = C * pi + pi * al - e * (ag + al)
    q = e * ag * pi
    disc = np.sqrt(b * b + 4 * C * q)
    p = np.zeros_like(rho)
    np.divide(2 * q, disc + b, out=p, where=(b >= 0) & (disc + b > 0))
    p = np.where(b < 0, (-b + disc) / (2 * C), p)
    if not np.isfinite(p).all() or np.any((p < 2e5) | (p > 2e7)):
        raise RuntimeError("pressure outside thermal EOS domain; no clipping")
    T = 1 / (ag / p + al / (p + pi))
    a = ag * T / p
    y = mg / rho
    bg, bl = y * c.gas_r, (1 - y) * c.liquid_r
    B = bg / p + bl / (p + pi)
    D = y * c.gas_cv + (1 - y) * c.liquid_cv + pi * bl / (p + pi)
    Bp = -bg / p**2 - bl / (p + pi) ** 2
    Dp = -pi * bl / (p + pi) ** 2
    dvdp = T * (Bp - B * (Dp + p * Bp) / (D + p * B))
    sound = np.sqrt(-1 / (rho * rho * dvdp))
    if (
        not np.isfinite(sound).all()
        or np.any((T < 220) | (T > 500))
        or np.any(np.abs(u) > 100)
        or np.any((a < -1e-12) | (a > 1 + 1e-12))
    ):
        raise RuntimeError("thermal EOS closure outside scope")
    return p, a, u, T, sound


def geometry(c):
    """Smooth diameter and elevation slope at arc-length stations."""
    s = np.linspace(0, c.length_m, c.cells + 1)
    dx = np.diff(s)
    d = c.diameter_m * (1 + c.diameter_variation * np.sin(2 * np.pi * s / c.length_m))
    A = np.pi * d * d / 4
    V = 0.5 * (A[:-1] + A[1:]) * dx
    slope = c.incline_sine * np.sin(2 * np.pi * (s[:-1] + 0.5 * dx) / c.length_m)
    xyz = np.column_stack(
        (
            np.r_[0, np.cumsum(dx * np.sqrt(1 - slope * slope))],
            np.zeros(c.cells + 1),
            np.r_[0, np.cumsum(dx * slope)],
        )
    )
    outer = d + 2 * c.wall_thickness_m
    Aw = np.pi * (outer * outer - d * d) / 4
    wall_cap = 0.5 * (Aw[:-1] + Aw[1:]) * dx * c.wall_density * c.wall_cp
    inner_surface = np.pi * 0.5 * (d[:-1] + d[1:]) * dx
    outer_surface = np.pi * 0.5 * (outer[:-1] + outer[1:]) * dx
    return s, xyz, d, A, V, slope, wall_cap, inner_surface, outer_surface


def controls(c, t):
    z = t / c.duration_s
    return (
        c.reference_pressure_pa + c.inlet_head_pa + (c.inlet_pulse_pa if 0.2 <= z < 0.5 else 0),
        c.initial_gas_fraction + (c.gas_fraction_pulse if 0.25 <= z < 0.5 else 0),
        c.initial_temperature_k + (c.inlet_temperature_pulse_k if 0.3 <= z < 0.65 else 0),
        c.reference_pressure_pa + (c.outlet_pulse_pa if 0.55 <= z < 0.8 else 0),
    )


def flux(c, U, t):
    p, a, u, T, _ = primitive(c, U)
    pin, ain, Tin, pout = controls(c, t)
    ghost_l = conserved(c, pin, ain if u[0] >= 0 else a[0], u[0], Tin if u[0] >= 0 else T[0])
    ghost_r = conserved(
        c,
        pout,
        a[-1] if u[-1] >= 0 else c.initial_gas_fraction,
        u[-1],
        T[-1] if u[-1] >= 0 else c.initial_temperature_k,
    )
    W = np.vstack((ghost_l, U, ghost_r))
    P, _, vel, _, sound = primitive(c, W)
    F = W * vel[:, None]
    F[:, 2] += P
    F[:, 3] += P * vel
    speed = np.maximum(np.abs(vel[:-1]) + sound[:-1], np.abs(vel[1:]) + sound[1:])
    return 0.5 * (F[1:] + F[:-1]) - 0.5 * speed[:, None] * (W[1:] - W[:-1]), speed


@dataclass(frozen=True)
class ThermalFlowlineResult:
    config: ThermalFlowlineConfig
    time_s: np.ndarray
    state: np.ndarray
    wall_temperature_k: np.ndarray
    face_station_m: np.ndarray
    face_xyz_m: np.ndarray
    face_diameter_m: np.ndarray
    volume_m3: np.ndarray
    wall_capacity_j_k: np.ndarray
    pressure_pa: np.ndarray
    gas_fraction: np.ndarray
    velocity_m_s: np.ndarray
    temperature_k: np.ndarray
    sound_m_s: np.ndarray
    step_time_s: np.ndarray
    step_boundary_integrals: np.ndarray
    step_area_impulse_ns: np.ndarray
    step_gravity_impulse_ns: np.ndarray
    step_friction_impulse_ns: np.ndarray
    step_gravity_work_j: np.ndarray
    step_friction_conversion_j: np.ndarray
    step_internal_heat_j: np.ndarray
    step_ambient_heat_j: np.ndarray
    step_storage: np.ndarray

    def diagnostics(self):
        return {
            "native_steps": len(self.step_time_s) - 1,
            "cells": self.config.cells,
            "pressure_range_pa": [float(self.pressure_pa.min()), float(self.pressure_pa.max())],
            "temperature_range_k": [
                float(self.temperature_k.min()),
                float(self.temperature_k.max()),
            ],
            "wall_temperature_range_k": [
                float(self.wall_temperature_k.min()),
                float(self.wall_temperature_k.max()),
            ],
            "gas_fraction_range": [float(self.gas_fraction.min()), float(self.gas_fraction.max())],
            "velocity_range_m_s": [float(self.velocity_m_s.min()), float(self.velocity_m_s.max())],
            "wall_heat_j": float(self.step_internal_heat_j.sum()),
            "ambient_heat_loss_j": float(self.step_ambient_heat_j.sum()),
            "friction_kinetic_to_internal_j": float(self.step_friction_conversion_j.sum()),
            "max_relative_closure": audit_thermal_flowline(self),
            "limitations": LIMITATIONS,
            "validated": False,
        }


def audit_thermal_flowline(r):
    """Independent discrete storage recurrence and snapshot EOS checks.

    Five storage columns: gas kg, liquid kg, fluid momentum N s,
    fluid total energy J and wall sensible energy J. Signed boundary
    fluxes already integrated in time and face area.
    """
    st = np.asarray(r.step_storage)
    names = ("gas", "liquid", "momentum", "fluid_energy", "wall_energy")
    delta = r.step_boundary_integrals[:, 0] - r.step_boundary_integrals[:, 1]
    rhs = np.column_stack((delta, np.zeros(len(delta))))
    rhs[:, 2] += r.step_area_impulse_ns + r.step_gravity_impulse_ns + r.step_friction_impulse_ns
    rhs[:, 3] += r.step_gravity_work_j - r.step_internal_heat_j
    rhs[:, 4] += r.step_internal_heat_j - r.step_ambient_heat_j
    residual = np.diff(st, axis=0) - rhs
    scale = np.maximum(1, np.abs(st[:-1]) + np.abs(st[1:]) + np.abs(rhs))
    maxima = np.max(np.abs(residual) / scale, axis=0)
    global_rhs = np.vstack((np.zeros(5), np.cumsum(rhs, axis=0)))
    global_scale = np.maximum(1, np.abs(st[0]) + np.abs(st) + np.abs(global_rhs))
    maxima = np.maximum(maxima, np.max(np.abs(st - st[0] - global_rhs) / global_scale, axis=0))
    indices = np.searchsorted(r.step_time_s, r.time_s - 1e-10)
    if np.max(np.abs(r.step_time_s[indices] - r.time_s)) > 1e-8:
        raise RuntimeError("missing step-aligned snapshots")
    snapshots = np.column_stack(
        (np.einsum("tcf,c->tf", r.state, r.volume_m3), r.wall_temperature_k @ r.wall_capacity_j_k)
    )
    maxima = np.maximum(
        maxima,
        np.max(
            np.abs(snapshots - st[indices])
            / np.maximum(1, np.abs(snapshots) + np.abs(st[indices])),
            axis=0,
        ),
    )
    recon = conserved(r.config, r.pressure_pa, r.gas_fraction, r.velocity_m_s, r.temperature_k)
    eos = float(np.max(np.abs(recon - r.state) / np.maximum(1, np.abs(recon) + np.abs(r.state))))
    total = st[:, 3] + st[:, 4]
    rhs_combined = global_rhs[:, 3] + global_rhs[:, 4]
    combined = float(
        np.max(
            np.abs(total - total[0] - rhs_combined)
            / np.maximum(1, np.abs(total) + abs(total[0]) + np.abs(rhs_combined))
        )
    )
    return dict(zip(names, map(float, maxima), strict=True), eos=eos, combined_energy=combined)


def solve_thermal_flowline(config=None):
    c = ThermalFlowlineConfig() if config is None else config
    if not isinstance(c, ThermalFlowlineConfig):
        raise TypeError("config must be ThermalFlowlineConfig")
    s, xyz, d, A, V, slope, Cw, Si, So = geometry(c)
    diameter = 0.5 * (d[:-1] + d[1:])
    U = np.tile(
        conserved(
            c,
            c.reference_pressure_pa,
            c.initial_gas_fraction,
            c.initial_velocity_m_s,
            c.initial_temperature_k,
        ),
        (c.cells, 1),
    )
    Tw = np.full(c.cells, c.initial_wall_k, dtype=float)
    ts = np.linspace(0, c.duration_s, c.snapshots)
    breaks = np.unique(
        np.round(np.r_[ts, c.duration_s * np.array([0.2, 0.25, 0.3, 0.5, 0.55, 0.65, 0.8])], 12)
    )
    H = [U.copy()]
    W = [Tw.copy()]
    step_t = [0.0]
    storage = [np.r_[V @ U, Cw @ Tw]]
    edge = []
    area = []
    grav = []
    fric = []
    work = []
    diss = []
    internal = []
    ambient = []
    Ki = c.inside_h * Si
    Ko = c.outside_h * So
    for start, end in zip(breaks[:-1], breaks[1:], strict=True):
        t = start
        while t < end - 1e-12:
            if len(step_t) > 2_000_000:
                raise RuntimeError("explicit work budget exhausted")
            p, _, _, T, _ = primitive(c, U)
            F, wave = flux(c, U, 0.5 * (start + end))
            # Conservative face-area CFL; wall and fluid thermal upper step limits.
            rate = (A[:-1] * wave[:-1] + A[1:] * wave[1:]) / (2 * V)
            thermal_cap = np.min(
                0.2 * (U[:, 0] * c.gas_cv + U[:, 1] * c.liquid_cv) * V / np.maximum(Ki, 1e-30)
            )
            wall_cap = np.min(0.2 * Cw / np.maximum(Ki + Ko, 1e-30))
            dt = min(end - t, c.max_step_s, c.cfl / max(rate), thermal_cap, wall_cap)
            if dt <= 1e-12:
                raise RuntimeError("unresolved step")
            F = F * A[:, None]
            U = U - dt * (F[1:] - F[:-1]) / V[:, None]
            # Quasi-1D pressure force on sloped area, stationary wall does no energy work.
            da = dt * p * np.diff(A) / V
            U[:, 2] += da
            primitive(c, U)
            rho = U[:, :2].sum(axis=1)
            old = U[:, 2].copy()
            dg = -dt * rho * G * slope
            U[:, 2] += dg
            gw = (U[:, 2] ** 2 - old**2) / (2 * rho)
            U[:, 3] += gw
            old = U[:, 2].copy()
            U[:, 2] = old / (1 + dt * c.darcy_friction * np.abs(old / rho) / (2 * diameter))
            df = U[:, 2] - old
            # Adiabatic drag conserves total energy; kinetic loss becomes internal.
            dd = (old**2 - U[:, 2] ** 2) / (2 * rho)
            _, _, _, T, _ = primitive(c, U)
            qi = dt * Ki * (T - Tw)
            qo = dt * Ko * (Tw - c.ambient_k)
            U[:, 3] -= qi / V
            Tw += (qi - qo) / Cw
            primitive(c, U)
            t += dt
            step_t.append(t)
            storage.append(np.r_[V @ U, Cw @ Tw])
            edge.append(dt * F[[0, -1]])
            area.append(float(V @ da))
            grav.append(float(V @ dg))
            fric.append(float(V @ df))
            work.append(float(V @ gw))
            diss.append(float(V @ dd))
            internal.append(float(sum(qi)))
            ambient.append(float(sum(qo)))
        if np.any(np.abs(ts[1:] - end) < 1e-10):
            H.append(U.copy())
            W.append(Tw.copy())
    H, W = np.asarray(H), np.asarray(W)
    p, a, u, T, sound = primitive(c, H)
    r = ThermalFlowlineResult(
        c,
        ts,
        H,
        W,
        s,
        xyz,
        d,
        V,
        Cw,
        p,
        a,
        u,
        T,
        sound,
        *map(np.asarray, (step_t, edge, area, grav, fric, work, diss, internal, ambient, storage)),
    )
    if max(audit_thermal_flowline(r).values()) > 1e-8:
        raise RuntimeError("thermal flowline ledger failed")
    return r
