"""Linearized elastic water-main transients on an elevated civil pipe path.

Conservative acoustic finite volumes in perturbations of the exact steady
piezometric pressure/friction balance. One constant circular cross section,
Korteweg wave speed, quasi-steady Darcy friction, fixed upstream total head,
smooth finite valve aperture and fixed downstream total head. Single liquid
only: stop on invalid absolute pressure; no cavitation, air pockets, rupture,
unsteady friction, pipe stresses or operating-pressure safety approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, pi

import numpy as np

from .water_hammer_moc import G, wave_speed

LIMITATIONS = (
    "Civil water-supply/process pipe; linearized elastic single-liquid acoustics, "
    "constant area, quasi-steady Darcy friction, elevation in total piezometric pressure, "
    "finite smooth aperture and reservoir heads. No local 3-D flow, cavitation/column separation, "
    "air pockets, unsteady friction, wall stress, rupture or pressure safety certification."
)


@dataclass(frozen=True)
class CivilWaterHammerConfig:
    length_m: float = 1200.0
    diameter_m: float = 0.489
    thickness_m: float = 0.00953
    rise_m: float = 8.0
    elevation_amplitude_m: float = 10.0
    lateral_amplitude_m: float = 34.0
    elastic_modulus_pa: float = 207e9
    poisson_ratio: float = 0.3
    water_bulk_pa: float = 2.19e9
    density_kg_m3: float = 998.2
    initial_velocity_m_s: float = 0.7
    friction_factor: float = 0.018
    upstream_head_m: float = 95.0
    downstream_head_m: float = 20.0
    closure_time_s: float = 8.0
    duration_s: float = 16.0
    atmospheric_pa: float = 101325.0
    vapor_pa: float = 2339.0
    pressure_margin_pa: float = 2000.0
    cells: int = 160
    cfl: float = 0.8
    max_dt_s: float = 0.05

    def __post_init__(self):
        vals = np.array(
            [
                self.length_m,
                self.diameter_m,
                self.thickness_m,
                self.elastic_modulus_pa,
                self.water_bulk_pa,
                self.density_kg_m3,
                self.initial_velocity_m_s,
                self.upstream_head_m,
                self.closure_time_s,
                self.duration_s,
                self.atmospheric_pa,
                self.vapor_pa,
                self.pressure_margin_pa,
                self.max_dt_s,
            ]
        )
        if not np.isfinite(vals).all() or vals.min() <= 0:
            raise ValueError("Positive finite water-main configuration required")
        if not (
            type(self.cells) is int
            and 16 <= self.cells <= 4096
            and 0 < self.cfl <= 1
            and 0 <= self.friction_factor <= 0.08
            and 0 <= self.poisson_ratio < 0.5
            and self.diameter_m / self.thickness_m > 25
            and self.duration_s >= self.closure_time_s
            and self.initial_velocity_m_s / self.wave_speed_m_s < 0.005
            and np.isfinite(
                [
                    self.rise_m,
                    self.elevation_amplitude_m,
                    self.lateral_amplitude_m,
                    self.downstream_head_m,
                ]
            ).all()
        ):
            raise ValueError("Outside declared linearized, single-liquid pipe domain")
        # Slopes are with respect to true arc length.
        if (
            abs(self.rise_m)
            + 2 * pi * abs(self.elevation_amplitude_m)
            + pi * abs(self.lateral_amplitude_m)
        ) / self.length_m >= 0.35:
            raise ValueError("Pipe centreline curvature/slope outside scoped civil geometry")
        if self.steady_valve_drop_pa <= 0:
            raise ValueError("Initial valve head drop must be positive")

    @property
    def area_m2(self):
        return pi * self.diameter_m**2 / 4

    @property
    def wave_speed_m_s(self):
        return wave_speed(
            self.water_bulk_pa,
            self.density_kg_m3,
            self.diameter_m,
            self.thickness_m,
            self.elastic_modulus_pa,
            1 - self.poisson_ratio**2,
        )

    @property
    def impedance_pa_s_m3(self):
        return self.density_kg_m3 * self.wave_speed_m_s / self.area_m2

    @property
    def q0_m3_s(self):
        return self.area_m2 * self.initial_velocity_m_s

    @property
    def steady_gradient_pa_m(self):
        return (
            -self.density_kg_m3
            * self.friction_factor
            * self.initial_velocity_m_s**2
            / (2 * self.diameter_m)
        )

    @property
    def steady_valve_drop_pa(self):
        return (
            self.density_kg_m3 * G * (self.upstream_head_m - self.downstream_head_m)
            + self.steady_gradient_pa_m * self.length_m
        )


def elevation(c, s):
    s = np.asarray(s)
    return c.rise_m * s / c.length_m + c.elevation_amplitude_m * np.sin(2 * pi * s / c.length_m)


def centreline(c, s):
    """Actual smooth geometry at arc-length coordinates; horizontal x integrated by quadrature."""
    s = np.asarray(s, dtype=float)
    if np.any((s < 0) | (s > c.length_m)):
        raise ValueError("Outside physical pipe centreline")
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = s[..., None] * (nodes + 1) / 2
    zprime = c.rise_m / c.length_m + 2 * pi * c.elevation_amplitude_m / c.length_m * np.cos(
        2 * pi * t / c.length_m
    )
    yprime = pi * c.lateral_amplitude_m / c.length_m * np.cos(pi * t / c.length_m)
    x = s / 2 * np.sum(weights * np.sqrt(1 - zprime**2 - yprime**2), axis=-1)
    y = c.lateral_amplitude_m * np.sin(pi * s / c.length_m)
    return np.stack((x, y, elevation(c, s)), axis=-1)


def aperture(c, t):
    """Smoothstep aperture, exactly one at t=0 and zero after finite closure."""
    x = np.clip(np.asarray(t) / c.closure_time_s, 0.0, 1.0)
    return (1 - x) ** 2 * (1 + 2 * x)


def _orifice(c, incoming, tau):
    # Solve signed Q through fixed downstream total head and characteristic.
    # Rationalized positive root avoids cancellation as aperture approaches zero.
    q0 = c.q0_m3_s
    cv = (tau * q0) ** 2 / c.steady_valve_drop_pa
    d = c.steady_valve_drop_pa + incoming + c.impedance_pa_s_m3 * q0
    if cv == 0:
        return 0.0
    zcv = c.impedance_pa_s_m3 * cv
    root = np.sqrt(zcv * zcv + 4 * cv * abs(d))
    return float(np.sign(d) * 2 * cv * abs(d) / (root + zcv)) if root + zcv > 0 else 0.0


def _faces(c, h, q, t):
    """Exact linear two-wave Riemann states; h/q are perturbations."""
    z = c.impedance_pa_s_m3
    H = np.empty(len(h) + 1)
    Q = np.empty_like(H)
    H[1:-1] = 0.5 * (h[:-1] + h[1:] + z * (q[:-1] - q[1:]))
    Q[1:-1] = 0.5 * (q[:-1] + q[1:] + (h[:-1] - h[1:]) / z)
    H[0] = 0.0
    Q[0] = q[0] - h[0] / z
    p = h[-1] + z * q[-1]
    Q[-1] = _orifice(c, p, float(aperture(c, t))) - c.q0_m3_s
    H[-1] = p - z * Q[-1]
    return H, Q


def _friction(c, q):
    Q = c.q0_m3_s + q
    return -c.friction_factor / (2 * c.diameter_m * c.area_m2) * (Q * np.abs(Q) - c.q0_m3_s**2)


def _pressure_abs(c, h, s):
    return (
        c.atmospheric_pa
        + c.density_kg_m3 * G * (c.upstream_head_m - elevation(c, s))
        + c.steady_gradient_pa_m * s
        + h
    )


def solve(c):
    """Native forward solve. All conservative time steps, raw face states and inventories retained."""
    dx = c.length_m / c.cells
    nsteps = ceil(c.duration_s / min(c.max_dt_s, c.cfl * dx / c.wave_speed_m_s))
    if nsteps > 60000:
        raise ValueError("Native space-time budget exceeded")
    t = np.linspace(0, c.duration_s, nsteps + 1)
    dt = t[1]
    x = (np.arange(c.cells) + 0.5) * dx
    xf = np.linspace(0, c.length_m, c.cells + 1)
    h = np.zeros((nsteps + 1, c.cells))
    q = np.zeros_like(h)
    H = np.empty((nsteps, c.cells + 1))
    Q = np.empty_like(H)
    src = np.empty((nsteps, c.cells))
    # The left endpoint aperture for each update is explicit; smooth ramp
    # and first-order time refinement are tested independently.
    for k in range(nsteps):
        H[k], Q[k] = _faces(c, h[k], q[k], t[k])
        src[k] = _friction(c, q[k])
        h[k + 1] = h[k] - dt / dx * c.density_kg_m3 * c.wave_speed_m_s**2 / c.area_m2 * np.diff(
            Q[k]
        )
        q[k + 1] = q[k] - dt / dx * c.area_m2 / c.density_kg_m3 * np.diff(H[k]) + dt * src[k]
        if (
            not np.isfinite(h[k + 1]).all()
            or not np.isfinite(q[k + 1]).all()
            or min(_pressure_abs(c, h[k + 1], x).min(), _pressure_abs(c, H[k], xf).min())
            <= c.vapor_pa + c.pressure_margin_pa
        ):
            raise ValueError(
                f"Single-liquid pressure envelope violated at step {k}; no continuation or fictional cavitation labels"
            )
        if np.max(abs(q[k + 1] + c.q0_m3_s)) / c.area_m2 / c.wave_speed_m_s >= 0.01:
            raise ValueError("Linear-acoustic velocity amplitude outside domain")
    Hf, Qf = _faces(c, h[-1], q[-1], t[-1])
    if _pressure_abs(c, Hf, xf).min() <= c.vapor_pa + c.pressure_margin_pa:
        raise ValueError("Final boundary pressure outside single-liquid domain")
    return dict(
        time_s=t,
        arc_m=x,
        face_arc_m=xf,
        centreline_m=centreline(c, x),
        perturbation_head_pa=h,
        perturbation_flow_m3_s=q,
        face_head_pa=H,
        face_flow_m3_s=Q,
        friction_flow_rate_m3_s2=src,
        pressure_abs_pa=_pressure_abs(c, h, x),
        flow_m3_s=q + c.q0_m3_s,
        final_face_head_pa=Hf,
        final_face_flow_m3_s=Qf,
        valve_aperture=aperture(c, t),
    )


def audit(c, r):
    """Independent dimensional mass, momentum, entropy and characteristic replay.

    Linearized mass inventory is A*h/a² [kg/m]; momentum is rho*q [kg/s].
    Perturbation acoustic energy uses A*h²/(2 rho a²)+rho*q²/(2 A) J/m;
    Riemann dissipation and explicit-Euler quadratic correction are retained,
    not mistaken for physical friction or full nonlinear fluid energy.
    """
    x = np.asarray(r["arc_m"])
    xf = np.asarray(r["face_arc_m"])
    t = np.asarray(r["time_s"])
    h = np.asarray(r["perturbation_head_pa"])
    q = np.asarray(r["perturbation_flow_m3_s"])
    hf = np.asarray(r["face_head_pa"])
    qf = np.asarray(r["face_flow_m3_s"])
    src = np.asarray(r["friction_flow_rate_m3_s2"])
    dx = c.length_m / c.cells
    dt = np.diff(t)
    if (
        h.shape != (len(t), c.cells)
        or q.shape != h.shape
        or hf.shape != (len(t) - 1, c.cells + 1)
        or qf.shape != hf.shape
        or src.shape != h[:-1].shape
        or not all(np.isfinite(v).all() for v in (t, h, q, hf, qf, src))
        or t[0] != 0
        or not np.isclose(t[-1], c.duration_s)
        or np.any(dt <= 0)
        or dt.max() > min(c.max_dt_s, c.cfl * dx / c.wave_speed_m_s) * (1 + 1e-10)
        or not np.allclose(x, (np.arange(c.cells) + 0.5) * dx)
        or not np.allclose(xf, np.linspace(0, c.length_m, c.cells + 1))
        or not np.allclose(h[0], 0.0)
        or not np.allclose(q[0], 0.0)
        or not np.allclose(r["centreline_m"], centreline(c, x))
        or not np.allclose(r["pressure_abs_pa"], _pressure_abs(c, h, x))
        or not np.allclose(r["flow_m3_s"], q + c.q0_m3_s)
        or not np.allclose(r["valve_aperture"], aperture(c, t))
    ):
        raise ValueError(
            "Native history, coordinate, initial or physical-pressure contract mismatch"
        )
    rho = c.density_kg_m3
    A = c.area_m2
    a = c.wave_speed_m_s
    Z = rho * a / A
    if (
        min(
            r["pressure_abs_pa"].min(),
            _pressure_abs(c, hf, xf).min(),
            _pressure_abs(c, r["final_face_head_pa"], xf).min(),
        )
        <= c.vapor_pa + c.pressure_margin_pa
    ):
        raise ValueError("Single liquid pressure envelope violated")
    # Riemann invariant replay, separate from solver formula.
    char_plus_err = hf[:, 1:] + Z * qf[:, 1:] - (h[:-1] + Z * q[:-1])
    char_minus_err = hf[:, :-1] - Z * qf[:, :-1] - (h[:-1] - Z * q[:-1])
    left_err = hf[:, 0]
    qval = qf[:, -1] + c.q0_m3_s
    dpval = c.steady_valve_drop_pa + hf[:, -1]
    valve_target = (
        aperture(c, t[:-1])
        * c.q0_m3_s
        * np.sign(dpval)
        * np.sqrt(abs(dpval) / c.steady_valve_drop_pa)
    )
    final_h, final_q = _faces(c, h[-1], q[-1], t[-1])
    if not np.allclose(r["final_face_head_pa"], final_h) or not np.allclose(
        r["final_face_flow_m3_s"], final_q
    ):
        raise ValueError("Final characteristic state mismatch")
    pressure_scale = max(Z * c.q0_m3_s, 1.0)
    char = float(
        max(np.max(abs(char_plus_err)), np.max(abs(char_minus_err)), np.max(abs(left_err)))
        / pressure_scale
    )
    valve = float(np.max(abs(qval - valve_target)) / c.q0_m3_s)
    friction = (
        -c.friction_factor
        / (2 * c.diameter_m * A)
        * ((q[:-1] + c.q0_m3_s) * abs(q[:-1] + c.q0_m3_s) - c.q0_m3_s**2)
    )
    if not np.allclose(src, friction, rtol=1e-10, atol=1e-12):
        raise ValueError("Native Darcy friction provenance mismatch")
    dmass = A / a**2 * dx * np.diff(h, axis=0)
    mflux = -rho * dt[:, None] * np.diff(qf, axis=1)
    dmom = rho * dx * np.diff(q, axis=0)
    mforce = dt[:, None] * (-A * np.diff(hf, axis=1) + rho * dx * friction)
    mass = float(np.max(abs(dmass - mflux)) / max(rho * c.q0_m3_s * dt.max(), 1e-12))
    mom = float(np.max(abs(dmom - mforce)) / max(A * pressure_scale * dt.max(), 1e-12))
    mass_global = float(
        np.max(abs(dmass.sum(1) + rho * dt * (qf[:, -1] - qf[:, 0])))
        / max(rho * c.q0_m3_s * dt.max(), 1e-12)
    )
    mom_global = float(
        np.max(abs(dmom.sum(1) - dt * (-A * (hf[:, -1] - hf[:, 0]) + rho * dx * friction.sum(1))))
        / max(A * pressure_scale * dt.max(), 1e-12)
    )
    E = dx * np.sum(A * h * h / (2 * rho * a * a) + rho * q * q / (2 * A), axis=1)
    work = dt * (hf[:, 0] * qf[:, 0] - hf[:, -1] * qf[:, -1])
    fric = dt * rho * dx / A * np.sum(q[:-1] * friction, axis=1)
    jumpH = np.diff(h[:-1], axis=1)
    jumpQ = np.diff(q[:-1], axis=1)
    dissip = -0.5 * dt * np.sum(jumpH * jumpH / Z + Z * jumpQ * jumpQ, axis=1)
    # Two physical-characteristic boundary corrections follow independently
    # from summation by parts of the entropy variables.
    dissip -= dt * (h[:-1, 0] - hf[:, 0]) * (q[:-1, 0] - qf[:, 0])
    dissip += dt * (h[:-1, -1] - hf[:, -1]) * (q[:-1, -1] - qf[:, -1])
    correction = dx * np.sum(
        A * np.diff(h, axis=0) ** 2 / (2 * rho * a * a) + rho * np.diff(q, axis=0) ** 2 / (2 * A),
        axis=1,
    )
    escale = max(np.max(abs(E)), np.max(abs(np.cumsum(work))), 1.0)
    energy = float(np.max(abs(np.diff(E) - work - fric - dissip - correction)) / escale)
    cumulative = float(
        np.max(abs(E[1:] - E[0] - np.cumsum(work + fric + dissip + correction))) / escale
    )
    if (
        max(char, valve, mass, mom, mass_global, mom_global, energy, cumulative) > 1e-8
        or np.max(fric) > 1e-8 * escale
        or np.max(dissip) > 1e-8 * escale
    ):
        raise ValueError("Water-main conservative acoustic ledger failed")
    return dict(
        characteristic_relative=char,
        valve_relative=valve,
        mass_relative=mass,
        momentum_relative=mom,
        global_mass_relative=mass_global,
        global_momentum_relative=mom_global,
        acoustic_energy_relative=energy,
        global_acoustic_energy_relative=cumulative,
        final_acoustic_energy_j=float(E[-1]),
        boundary_perturbation_work_j=float(work.sum()),
        friction_perturbation_loss_j=float(-fric.sum()),
        numerical_riemann_loss_j=float(-dissip.sum()),
        euler_quadratic_correction_j=float(correction.sum()),
        min_pressure_abs_pa=float(r["pressure_abs_pa"].min()),
        max_pressure_abs_pa=float(r["pressure_abs_pa"].max()),
        wave_speed_m_s=a,
        steps=len(dt),
        travel_time_s=c.length_m / a,
        final_valve_flow_m3_s=float(r["final_face_flow_m3_s"][-1] + c.q0_m3_s),
    )
