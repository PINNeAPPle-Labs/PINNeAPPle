"""Civil agricultural soil-bin, smooth rigid wheel, quasi-static contact model.

Native midpoint quadrature across a piecewise Bekker-Wong arc and width.
Uniform contact constitutive law across width, no 3D soil continuum, lugs,
vehicle dynamics, landing, military use or operational performance prediction.
Synthetic soil coefficients; no measured agricultural calibration.
"""

from dataclasses import dataclass

import numpy as np

from ..particle_dynamics.terramechanics import SoilParams, WheelParams
from .bekker_wong import BekkerWongSolver

LIMITATIONS = (
    "Stationary low-speed civilian agricultural soil-bin single smooth rigid "
    "wheel test. Bekker pressure-sinkage and Janosi-Hanamoto shear are empirical "
    "synthetic constitutive laws uniform across width; not resolved soil FEM/DEM, "
    "tread, rut evolution, tractor dynamics, landing or field qualification."
)


@dataclass(frozen=True)
class SoilBinConfig:
    radius_m: float = 0.28
    width_m: float = 0.15
    sinkage_fraction: float = 0.10
    slip: float = 0.12
    rotation_rad_s: float = 0.8
    cohesion_pa: float = 1000.0
    friction_deg: float = 28.0
    shear_length_m: float = 0.025
    cohesion_modulus_n_m2: float = 1200.0
    friction_modulus_n_m3: float = 250000.0
    rear_angle_ratio: float = 0.25
    a0: float = 0.40
    a1: float = 0.15
    n_angle: int = 40
    n_width: int = 5

    def validate(self):
        vals = (
            self.radius_m,
            self.width_m,
            self.sinkage_fraction,
            self.rotation_rad_s,
            self.shear_length_m,
            self.friction_modulus_n_m3,
        )
        if not all(np.isfinite(x) and x > 0 for x in vals):
            raise ValueError("Finite positive soil-bin geometry and conditions required")
        if (
            not 0.18 <= self.radius_m <= 0.40
            or not 0.08 <= self.width_m <= 0.24
            or not 0.025 <= self.sinkage_fraction <= 0.16
        ):
            raise ValueError("Outside civilian laboratory smooth wheel scope")
        if (
            not np.isfinite(self.slip)
            or not 0 <= self.slip <= 0.25
            or not self.rotation_rad_s * self.radius_m <= 0.35
        ):
            raise ValueError("Only low speed, modest driven slip in soil-bin scope")
        if not all(
            np.isfinite(x) and x >= 0 for x in (self.cohesion_pa, self.cohesion_modulus_n_m2)
        ):
            raise ValueError("Nonnegative soil cohesion required")
        if not 5 <= self.friction_deg <= 40 or not 0 <= self.rear_angle_ratio <= 0.5:
            raise ValueError("Synthetic material scope")
        if not 0.05 <= self.a0 + self.a1 * self.slip <= 0.9:
            raise ValueError("Peak location must be strictly inside contact arc")
        if (
            type(self.n_angle) is not int
            or type(self.n_width) is not int
            or not 4 <= self.n_angle <= 4000
            or not 1 <= self.n_width <= 64
        ):
            raise ValueError("Finite contact integration mesh")


def contact(c):
    c.validate()
    tf = np.arccos(1 - c.sinkage_fraction)
    tm = (c.a0 + c.a1 * c.slip) * tf
    tr = -c.rear_angle_ratio * tf
    theta = []
    w = []
    front = []
    for i, (lo, hi) in enumerate(((tr, tm), (tm, tf))):
        dx = (hi - lo) / c.n_angle
        theta.extend(lo + (np.arange(c.n_angle) + 0.5) * dx)
        w.extend(np.full(c.n_angle, dx))
        front.extend(np.full(c.n_angle, bool(i)))
    theta = np.asarray(theta)
    weights = np.asarray(w)
    front = np.asarray(front)
    width = (np.arange(c.n_width) + 0.5) * c.width_m / c.n_width - c.width_m / 2
    T, Y = np.meshgrid(theta, width, indexing="ij")
    area = np.broadcast_to(weights[:, None] * c.radius_m * c.width_m / c.n_width, T.shape).copy()
    return tf, tm, tr, T, Y, area, np.broadcast_to(front[:, None], T.shape).copy()


def _stresses(c, tf, tm, tr, t):
    theta_star = np.where(t >= tm, t, tf - (t - tr) / (tm - tr) * (tf - tm))
    depth = c.radius_m * np.maximum(np.cos(theta_star) - np.cos(tf), 0.0)
    # Linear pressure-sinkage, n=1; coefficient units explicit.
    p = (c.cohesion_modulus_n_m2 / c.width_m + c.friction_modulus_n_m3) * depth
    j = c.radius_m * ((tf - t) - (1 - c.slip) * (np.sin(tf) - np.sin(t)))
    cap = c.cohesion_pa + p * np.tan(np.radians(c.friction_deg))
    tau = np.sign(j) * cap * (-np.expm1(-np.abs(j) / c.shear_length_m))
    return p, tau, j, cap


def solve(c=SoilBinConfig()):
    tf, tm, tr, t, y, area, front = contact(c)
    p, tau, j, cap = _stresses(c, tf, tm, tr, t)
    v = c.rotation_rad_s * c.radius_m * (1 - c.slip)
    slip_velocity = c.rotation_rad_s * c.radius_m - v * np.cos(t)
    x = c.radius_m * np.sin(t)
    z = c.radius_m * (1 - c.sinkage_fraction) - c.radius_m * np.cos(t)
    coords = np.stack((x, y, z), axis=-1)
    fx = (tau * np.cos(t) - p * np.sin(t)) * area
    fz = (p * np.cos(t) + tau * np.sin(t)) * area
    moment = c.radius_m * tau * area
    shear = tau * slip_velocity * area
    compaction = p * v * np.sin(t) * area
    return {
        "theta_rad": t,
        "width_m": y,
        "contact_area_m2": area,
        "front_mask": front,
        "coordinates_m": coords,
        "pressure_pa": p,
        "shear_pa": tau,
        "shear_displacement_m": j,
        "shear_cap_pa": cap,
        "relative_tangential_velocity_m_s": slip_velocity,
        "horizontal_force_n": fx,
        "vertical_force_n": fz,
        "moment_nm": moment,
        "shear_power_w": shear,
        "normal_traction_power_w": compaction,
        "global": np.array([fx.sum(), fz.sum(), moment.sum(), shear.sum(), compaction.sum()]),
    }


def adaptive_reference(c):
    """Existing independently integrated legacy point model, fully overridden civil bin parameters."""
    s = SoilParams(
        c=c.cohesion_pa,
        phi_deg=c.friction_deg,
        K=c.shear_length_m,
        k_c=c.cohesion_modulus_n_m2,
        k_phi=c.friction_modulus_n_m3,
        n=1.0,
        rho=1500.0,
        g=9.81,
        a0=c.a0,
        a1=c.a1,
    )
    w = WheelParams(R=c.radius_m, b=c.width_m)
    obj = BekkerWongSolver(soil=s, wheel=w, rear_angle_ratio=c.rear_angle_ratio)
    return np.asarray(obj.forces(c.slip, c.radius_m * c.sinkage_fraction))


def front_normal_exact(c, tf, tm):
    # Analytical integrals of the front n=1 pressure component.
    pref = (
        c.radius_m**2 * c.width_m * (c.cohesion_modulus_n_m2 / c.width_m + c.friction_modulus_n_m3)
    )
    fx = -0.5 * pref * (np.cos(tm) - np.cos(tf)) ** 2
    fz = pref * (
        0.5 * (tf - tm)
        + 0.25 * (np.sin(2 * tf) - np.sin(2 * tm))
        - np.cos(tf) * (np.sin(tf) - np.sin(tm))
    )
    return np.array([fx, fz])


def audit(c, r):
    tf, tm, tr, t, y, area, front = contact(c)
    for key, expected in (
        ("theta_rad", t),
        ("width_m", y),
        ("contact_area_m2", area),
        ("front_mask", front),
    ):
        if not np.array_equal(r[key], expected):
            raise ValueError("Contact quadrature geometry mismatch")
    q = np.stack(
        (c.radius_m * np.sin(t), y, c.radius_m * (1 - c.sinkage_fraction) - c.radius_m * np.cos(t)),
        axis=-1,
    )
    if not np.array_equal(r["coordinates_m"], q):
        raise ValueError("Native contact point mismatch")
    p, tau, j, cap = _stresses(c, tf, tm, tr, t)
    rec = {
        k: np.asarray(r[k])
        for k in (
            "pressure_pa",
            "shear_pa",
            "shear_displacement_m",
            "shear_cap_pa",
            "relative_tangential_velocity_m_s",
            "horizontal_force_n",
            "vertical_force_n",
            "moment_nm",
            "shear_power_w",
            "normal_traction_power_w",
        )
    }
    if not all(x.shape == t.shape and np.isfinite(x).all() for x in rec.values()):
        raise ValueError("Invalid native contact fields")
    p0 = rec["pressure_pa"]
    tau0 = rec["shear_pa"]
    scale = max(float(np.max(p)), float(np.max(cap)), 1.0)
    constitutive = float(
        max(np.max(abs(p - p0)), np.max(abs(tau - tau0)), np.max(abs(cap - rec["shear_cap_pa"])))
        / scale
    )
    shear_displacement = float(np.max(abs(j - rec["shear_displacement_m"])))
    v = c.rotation_rad_s * c.radius_m * (1 - c.slip)
    vel = c.radius_m * c.rotation_rad_s - v * np.cos(t)
    fx = (tau0 * np.cos(t) - p0 * np.sin(t)) * area
    fz = (p0 * np.cos(t) + tau0 * np.sin(t)) * area
    my = c.radius_m * tau0 * area
    shear = tau0 * vel * area
    normal = p0 * v * np.sin(t) * area
    native = (fx, fz, my, shear, normal)
    keys = (
        "horizontal_force_n",
        "vertical_force_n",
        "moment_nm",
        "shear_power_w",
        "normal_traction_power_w",
    )
    replay = max(
        float(np.max(abs(a - rec[k])) / max(np.max(abs(a)), 1e-20))
        for a, k in zip(native, keys, strict=True)
    )
    totals = np.array([a.sum() for a in native])
    if np.asarray(r["global"]).shape != (5,) or not np.isfinite(r["global"]).all():
        raise ValueError("Invalid resultants")
    global_replay = float(np.max(abs(totals - r["global"]) / np.maximum(abs(totals), 1e-20)))
    power_in = totals[2] * c.rotation_rad_s
    power_out = totals[0] * v
    power_rel = abs(power_in - power_out - totals[3] - totals[4]) / max(
        abs(power_in), abs(power_out), abs(totals[3]) + abs(totals[4]), 1e-20
    )
    exact_front = front_normal_exact(c, tf, tm)
    front_num = np.array(
        [
            np.sum(-p0[front] * np.sin(t[front]) * area[front]),
            np.sum(p0[front] * np.cos(t[front]) * area[front]),
        ]
    )
    front_err = float(
        np.linalg.norm(front_num - exact_front) / max(np.linalg.norm(exact_front), 1e-20)
    )
    reference = adaptive_reference(c)
    # Compare force/torque through a common dimensional scale, not raw mixed units.
    refscale = np.array([abs(reference[1]), abs(reference[1]), abs(reference[1]) * c.radius_m])
    err = float(np.linalg.norm((totals[:3] - reference) / np.maximum(refscale, 1e-20)))
    component_error = float(np.max(abs(totals[:3] - reference) / np.maximum(abs(reference), 1e-8)))
    return {
        "contact_cells": int(t.size),
        "contact_arc_area_m2": float(area.sum()),
        "pressure_max_pa": float(p0.max()),
        "shear_max_pa": float(abs(tau0).max()),
        "horizontal_reaction_n": float(totals[0]),
        "vertical_reaction_n": float(totals[1]),
        "moment_nm": float(totals[2]),
        "shear_power_w": float(totals[3]),
        "normal_traction_power_w": float(totals[4]),
        "power_input_w": float(power_in),
        "signed_translation_work_w": float(power_out),
        "power_relative": float(power_rel),
        "constitutive_relative": constitutive,
        "shear_displacement_replay_m": shear_displacement,
        "tangential_velocity_replay_m_s": float(
            np.max(abs(vel - rec["relative_tangential_velocity_m_s"]))
        ),
        "local_replay_relative": float(replay),
        "global_replay_relative": global_replay,
        "pressure_negativity_pa": float(max(0.0, -p0.min())),
        "shear_cap_violation_pa": float(max(0.0, np.max(abs(tau0) - cap))),
        "negative_shear_power_w": float(max(0.0, -shear.min())),
        "adaptive_force_scaled_l2": err,
        "adaptive_component_max_relative": component_error,
        "front_normal_analytic_relative": front_err,
    }
