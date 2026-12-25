"""Stationary civil compressed-air receiver and utility aftercooler transient.

No compressor rotor, meanline, blade, aerospace, propulsion or hardware design.
Prescribed benign utility flows and illustrative thermodynamics, not a calibrated
machine, control or pressure-vessel assessment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root

LIMITATIONS = (
    "Stationary civilian workshop/process compressed-air utility, ideal-gas lumped receiver "
    "and radial metal wall conduction, illustrative prescribed flow duty and compressor "
    "isentropic efficiency/aftercooler UA. No rotating machinery or aviation/propulsion model, "
    "compressor map, heat exchanger spatial CFD, real-gas/moisture, pressure-vessel strength, "
    "safety relief design, certified pressure rating or plant calibration."
)
R = 287.05
CP = 1004.675
CV = CP - R
GAMMA = CP / CV


@dataclass(frozen=True)
class AirUtilityConfig:
    barrel_length_m: float = 1.2
    inner_radius_m: float = 0.33
    wall_m: float = 0.006
    ambient_k: float = 295.0
    ambient_pa: float = 101325.0
    initial_pa: float = 140000.0
    inlet_kg_s: float = 0.0038
    demand_kg_s: float = 0.0018
    compressor_efficiency: float = 0.75
    cooler_ua_w_k: float = 7.0
    inner_h_w_m2_k: float = 7.0
    outer_h_w_m2_k: float = 5.0
    steel_k_w_m_k: float = 16.0
    steel_rho_kg_m3: float = 7900.0
    steel_cp_j_kg_k: float = 490.0
    duration_s: float = 160.0
    steps: int = 80
    wall_cells: int = 2

    def validate(self):
        v = np.array(
            [
                self.barrel_length_m,
                self.inner_radius_m,
                self.wall_m,
                self.ambient_k,
                self.ambient_pa,
                self.initial_pa,
                self.inlet_kg_s,
                self.demand_kg_s,
                self.compressor_efficiency,
                self.cooler_ua_w_k,
                self.inner_h_w_m2_k,
                self.outer_h_w_m2_k,
                self.steel_k_w_m_k,
                self.steel_rho_kg_m3,
                self.steel_cp_j_kg_k,
                self.duration_s,
            ]
        )
        if not np.isfinite(v).all() or np.min(v) < 0:
            raise ValueError("nonnegative finite civil utility inputs required")
        if not (
            0.5 <= self.barrel_length_m <= 2.0
            and 0.20 <= self.inner_radius_m <= 0.5
            and 0.002 <= self.wall_m <= 0.02
            and 280 <= self.ambient_k <= 315
            and 0.95e5 <= self.ambient_pa <= 1.05e5
            and self.ambient_pa <= self.initial_pa <= 2e5
            and self.inlet_kg_s <= 0.008
            and self.demand_kg_s <= 0.008
            and 0.5 <= self.compressor_efficiency <= 1.0
            and self.steel_k_w_m_k > 0
            and self.steel_rho_kg_m3 > 0
            and self.steel_cp_j_kg_k > 0
            and 0 < self.duration_s <= 400
        ):
            raise ValueError("outside modest stationary civil utility research envelope")
        if not (
            isinstance(self.steps, int)
            and 10 <= self.steps <= 3000
            and isinstance(self.wall_cells, int)
            and 1 <= self.wall_cells <= 16
        ):
            raise ValueError("unsupported spatial or temporal resolution")


def volume(c, r):
    return np.pi * r * r * c.barrel_length_m + 4 * np.pi * r**3 / 3


def area(c, r):
    return 2 * np.pi * r * c.barrel_length_m + 4 * np.pi * r * r


def mesh(c):
    c.validate()
    face = np.linspace(c.inner_radius_m, c.inner_radius_m + c.wall_m, c.wall_cells + 1)
    center = (face[1:] + face[:-1]) / 2
    capacities = np.diff(volume(c, face)) * c.steel_rho_kg_m3 * c.steel_cp_j_kg_k
    # Cylindrical barrel and hemispherical-cap radial heat transfer represented
    # by a shared area function and one circumferentially uniform wall field.
    cond = c.steel_k_w_m_k * area(c, face[1:-1]) / np.diff(center)
    return float(volume(c, c.inner_radius_m)), face, center, capacities, cond


def duty(c, t, blowdown=False):
    if blowdown:
        return 0.0, c.demand_kg_s
    phase = 2 * np.pi * t / c.duration_s
    return c.inlet_kg_s * (0.70 + 0.30 * np.cos(phase)), c.demand_kg_s * (
        1 + 0.20 * np.sin(2 * phase)
    )


def flux(c, m, tgas, twall, tm, geo, blowdown=False):
    vol, face, _, _, cond = geo
    mi, mo = duty(c, tm, blowdown)
    p = m * R * tgas / vol
    # Only the thermodynamic boundary of a prescribed civil utility machine;
    # no machine design or pressure-ratio optimisation. Inlet flow zero in
    # the insulated blowdown comparison.
    ratio = max(1.0, p / c.ambient_pa)
    ideal = c.ambient_k * ratio ** ((GAMMA - 1) / GAMMA)
    delivery = c.ambient_k + (ideal - c.ambient_k) / c.compressor_efficiency
    after = c.ambient_k + (delivery - c.ambient_k) * np.exp(-c.cooler_ua_w_k / max(mi * CP, 1e-20))
    compressor = mi * CP * (delivery - c.ambient_k)
    cooler = mi * CP * (delivery - after)
    # Include half-cell conduction in series with each convection film.
    ai, ao = area(c, face[[0, -1]])
    half = (face[1] - face[0]) / 2
    gi = ai / (1 / c.inner_h_w_m2_k + half / c.steel_k_w_m_k) if c.inner_h_w_m2_k else 0.0
    go = ao / (1 / c.outer_h_w_m2_k + half / c.steel_k_w_m_k) if c.outer_h_w_m2_k else 0.0
    q = np.r_[
        gi * (tgas - twall[0]), cond * (twall[:-1] - twall[1:]), go * (twall[-1] - c.ambient_k)
    ]
    return mi, mo, mi * CP * after, mo * CP * tgas, q, compressor, cooler, delivery, after


def solve(c, *, blowdown=False):
    geo = mesh(c)
    vol, _, _, cap, _ = geo
    times = np.linspace(0, c.duration_s, c.steps + 1)
    dt = times[1]
    mass = np.empty(len(times))
    mass[0] = c.initial_pa * vol / (R * c.ambient_k)
    temp = np.full((len(times), c.wall_cells + 1), c.ambient_k)
    fluxlog = np.empty((c.steps, 8))
    heat = np.empty((c.steps, c.wall_cells + 1))
    for j, tm in enumerate((times[1:] + times[:-1]) / 2):
        mi, mo = duty(c, tm, blowdown)
        m0 = mass[j]
        m1 = m0 + dt * (mi - mo)
        mass[j + 1] = m1
        if m1 <= 0:
            raise ValueError("receiver depletion outside scope")
        prev = temp[j]

        def residual(next_t, m0=m0, m1=m1, prev=prev, tm=tm):
            mid = (prev + next_t) / 2
            _, _, hin, hout, q, *_ = flux(c, (m0 + m1) / 2, mid[0], mid[1:], tm, geo, blowdown)
            gas = CV * (m1 * next_t[0] - m0 * prev[0]) - dt * (hin - hout - q[0])
            wall = cap * (next_t[1:] - prev[1:]) - dt * (q[:-1] - q[1:])
            return np.r_[gas / (CV * m1), wall / cap]

        fit = root(residual, prev, method="hybr", options={"xtol": 1e-10})
        if np.linalg.norm(residual(fit.x), ord=np.inf) > 1e-8:
            raise ValueError("civil receiver midpoint solve failed")
        temp[j + 1] = fit.x
        mid = (prev + fit.x) / 2
        mi, mo, hin, hout, q, w, qa, td, ta = flux(
            c, (m0 + m1) / 2, mid[0], mid[1:], tm, geo, blowdown
        )
        fluxlog[j] = [mi, mo, hin, hout, w, qa, td, ta]
        heat[j] = q
    return {
        "time_s": times,
        "gas_mass_kg": mass,
        "temperature_k": temp,
        "pressure_pa": mass * R * temp[:, 0] / vol,
        "midpoint_flux": fluxlog,
        "wall_face_heat_w": heat,
        "radial_faces_m": geo[1],
        "wall_capacity_j_k": cap,
    }


def audit(c, r, *, blowdown=False):
    geo = mesh(c)
    vol, faces, _, cap, _ = geo
    t = np.asarray(r["time_s"])
    m = np.asarray(r["gas_mass_kg"])
    v = np.asarray(r["temperature_k"])
    p = np.asarray(r["pressure_pa"])
    f = np.asarray(r["midpoint_flux"])
    q = np.asarray(r["wall_face_heat_w"])
    if (
        not np.array_equal(t, np.linspace(0, c.duration_s, c.steps + 1))
        or not np.array_equal(r["radial_faces_m"], faces)
        or not np.array_equal(r["wall_capacity_j_k"], cap)
        or v.shape != (len(t), c.wall_cells + 1)
        or m.shape != t.shape
        or p.shape != t.shape
        or f.shape != (c.steps, 8)
        or q.shape != (c.steps, c.wall_cells + 1)
        or not all(np.isfinite(a).all() for a in (m, v, p, f, q))
    ):
        raise ValueError("invalid receiver native archive")
    dt = np.diff(t)
    if not np.isclose(m[0], c.initial_pa * vol / (R * c.ambient_k), rtol=1e-12) or not np.all(
        v[0] == c.ambient_k
    ):
        raise ValueError("initial receiver state mismatch")
    reconstructed = []
    heat = []
    for j, tm in enumerate((t[:-1] + t[1:]) / 2):
        mid = (v[j] + v[j + 1]) / 2
        mi, mo, hin, hout, qq, w, qa, td, ta = flux(
            c, (m[j] + m[j + 1]) / 2, mid[0], mid[1:], tm, geo, blowdown
        )
        reconstructed.append([mi, mo, hin, hout, w, qa, td, ta])
        heat.append(qq)
    fr = np.array(reconstructed)
    qr = np.array(heat)
    if not np.allclose(f, fr, rtol=1e-10, atol=1e-10) or not np.allclose(
        q, qr, rtol=1e-10, atol=1e-9
    ):
        raise ValueError("midpoint flux replay failed")
    mr = np.diff(m) - dt * (fr[:, 0] - fr[:, 1])
    du = np.diff(m * v[:, 0] * CV)
    dw = np.diff(v[:, 1:], axis=0) * cap
    er = du - dt * (fr[:, 2] - fr[:, 3] - qr[:, 0])
    wr = dw - dt[:, None] * (qr[:, :-1] - qr[:, 1:])
    # System ledger also includes inlet ambient enthalpy, external compression
    # shaft work and rejected aftercooler heat (no double-counting).
    total = (
        du
        + dw.sum(axis=1)
        - dt * (fr[:, 0] * CP * c.ambient_k + fr[:, 4] - fr[:, 5] - fr[:, 3] - qr[:, -1])
    )
    power_scale = max(1.0, float(np.max(abs(fr[:, 2:6]))) * max(dt))
    e_scale = max(1.0, float(np.sum(dt * (abs(fr[:, 2]) + abs(fr[:, 3]) + abs(qr[:, -1])))))
    metrics = {
        "mass_relative": float(np.max(abs(mr)) / max(m[0], np.sum(dt * fr[:, 0]))),
        "gas_energy_relative": float(np.max(abs(er)) / power_scale),
        "wall_energy_relative": float(np.max(abs(wr)) / power_scale),
        "system_energy_relative": float(abs(np.sum(total)) / e_scale),
        "eos_relative": float(np.max(abs(p - m * R * v[:, 0] / vol)) / c.initial_pa),
        "wall_volume_relative": float(
            abs(
                np.sum(cap) / (c.steel_cp_j_kg_k * c.steel_rho_kg_m3) - (volume(c, faces[-1]) - vol)
            )
            / volume(c, faces[-1])
        ),
        "min_pressure_pa": float(p.min()),
        "max_pressure_pa": float(p.max()),
        "max_gas_k": float(v[:, 0].max()),
        "final_pressure_pa": float(p[-1]),
        "shaft_work_j": float(dt @ fr[:, 4]),
        "aftercooler_heat_j": float(dt @ fr[:, 5]),
        "wall_ambient_heat_j": float(dt @ qr[:, -1]),
    }
    if (
        max(
            metrics[k]
            for k in (
                "mass_relative",
                "gas_energy_relative",
                "wall_energy_relative",
                "system_energy_relative",
                "eos_relative",
                "wall_volume_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError("native receiver balance failed")
    if (
        min(m) <= 0
        or np.min(v) < 250
        or np.max(v) > 420
        or min(p) < 0.98 * c.ambient_pa
        or max(p) > 2.6e5
    ):
        raise ValueError("outside modest stationary receiver state envelope")
    if blowdown:
        exact = c.ambient_k * (m / m[0]) ** (GAMMA - 1)
        ep = c.initial_pa * (m / m[0]) ** GAMMA
        metrics["blowdown_temperature_relative"] = float(
            np.linalg.norm(v[:, 0] - exact) / np.linalg.norm(exact)
        )
        metrics["blowdown_pressure_relative"] = float(np.linalg.norm(p - ep) / np.linalg.norm(ep))
    return metrics
