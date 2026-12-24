"""Civil solid-state multipass moving-source thermal and section plasticity study.

The rectangular parent plate is prefilled and bonded. The 3-D heat solver is
conservative; uniaxial section fibres have independently equilibrated axial
force and two moments, not a compatible 3-D tensor stress field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

LIMITATIONS = (
    "Fixed bonded rectangular plate, prescribed Gaussian heat, constant thermal properties, subsolidus only; "
    "no filler activation, fusion pool, phase changes or weld metallurgy. Sequential uniaxial section fibres, "
    "no inter-section compatibility, transverse stress, fixture contact, stress/thermal feedback, "
    "material calibration, crack prediction or weld qualification."
)


@dataclass(frozen=True)
class WeldingConfig:
    length_m: float = 0.18
    width_m: float = 0.08
    thickness_m: float = 0.008
    nx: int = 16
    ny: int = 8
    nz: int = 3
    ambient_k: float = 300.0
    conductivity_w_m_k: float = 32.0
    density_kg_m3: float = 7800.0
    cp_j_kg_k: float = 650.0
    film_w_m2_k: float = 42.0
    passes: int = 2
    pass_spacing_m: float = 0.010
    margin_m: float = 0.025
    source_sigma_x_m: float = 0.010
    source_sigma_y_m: float = 0.007
    source_sigma_z_m: float = 0.002
    electrical_power_w: float = 3500.0
    absorption: float = 0.65
    speed_m_s: float = 0.005
    interpass_s: float = 18.0
    cooling_s: float = 1450.0
    hazard_threshold_k: float = 800.0
    solidus_limit_k: float = 1650.0
    young_pa: float = 190e9
    yield_ambient_pa: float = 280e6
    hardening_pa: float = 1.5e9
    expansion_k_inv: float = 12e-6
    hot_yield_fraction: float = 0.18
    mechanical_active_step_s: float = 1.0
    mechanical_cool_step_s: float = 8.0
    thermal_max_step_s: float = 0.4
    stability_fraction: float = 0.8

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("finite input required")
        for n in ("nx", "ny", "nz"):
            if type(getattr(self, n)) is not int or getattr(self, n) < 2:
                raise ValueError("at least two cells per direction")
        if type(self.passes) is not int or not 2 <= self.passes <= 5:
            raise ValueError("two to five distinct passes required")
        positive = (
            "length_m",
            "width_m",
            "thickness_m",
            "conductivity_w_m_k",
            "density_kg_m3",
            "cp_j_kg_k",
            "pass_spacing_m",
            "margin_m",
            "source_sigma_x_m",
            "source_sigma_y_m",
            "source_sigma_z_m",
            "speed_m_s",
            "cooling_s",
            "young_pa",
            "yield_ambient_pa",
            "hardening_pa",
            "expansion_k_inv",
            "mechanical_active_step_s",
            "mechanical_cool_step_s",
            "thermal_max_step_s",
        )
        if any(getattr(self, name) <= 0 for name in positive):
            raise ValueError("positive geometry/material/time inputs required")
        if min(self.electrical_power_w, self.film_w_m2_k, self.interpass_s) < 0:
            raise ValueError("negative source, film or delay")
        if not (
            0 <= self.absorption <= 1
            and 0 < self.stability_fraction <= 1
            and 0 < self.hot_yield_fraction <= 1
        ):
            raise ValueError("invalid fractions")
        if not (
            2 * self.margin_m < self.length_m
            and (self.passes - 1) * self.pass_spacing_m < self.width_m
            and 250 <= self.ambient_k < self.hazard_threshold_k < self.solidus_limit_k <= 1750
        ):
            raise ValueError("path or thermal domain invalid")
        if self.nx * self.ny * self.nz > 200000:
            raise ValueError("reference cell budget exceeded")

    @property
    def pass_duration_s(self):
        return (self.length_m - 2 * self.margin_m) / self.speed_m_s

    @property
    def duration_s(self):
        return (
            self.passes * self.pass_duration_s
            + (self.passes - 1) * self.interpass_s
            + self.cooling_s
        )

    @property
    def absorbed_power_w(self):
        return self.electrical_power_w * self.absorption


def axes_for(c):
    return tuple(
        np.linspace(0, length, n + 1)
        for length, n in ((c.length_m, c.nx), (c.width_m, c.ny), (c.thickness_m, c.nz))
    )


def schedule(c):
    t = 0.0
    pieces = []
    for i in range(c.passes):
        end = t + c.pass_duration_s
        pieces.append((t, end, i))
        t = end
        if i < c.passes - 1 and c.interpass_s > 0:
            pieces.append((t, t + c.interpass_s, -1))
            t += c.interpass_s
    pieces.append((t, t + c.cooling_s, -1))
    return pieces


def source_position(c, pass_id, fraction):
    x = c.margin_m + (c.length_m - 2 * c.margin_m) * (
        fraction if pass_id % 2 == 0 else 1 - fraction
    )
    y = c.width_m / 2 + (pass_id - (c.passes - 1) / 2) * c.pass_spacing_m
    return np.array([x, y, c.thickness_m])


def source_weights(axes, position, sigmas):
    """Integrate Gaussian over box faces and normalize finite-domain absorption."""
    weights = []
    for edges, center, sigma in zip(axes, position, sigmas, strict=True):
        w = 0.5 * np.diff(erf((edges - center) / (np.sqrt(2) * sigma)))
        if w.sum() <= 0:
            raise ValueError("unresolved or exterior source")
        weights.append(w / w.sum())
    return weights[0][:, None, None] * weights[1][None, :, None] * weights[2][None, None, :]


def section_basis(c):
    y = (np.arange(c.ny) + 0.5) / c.ny * 2 - 1
    z = (np.arange(c.nz) + 0.5) / c.nz * 2 - 1
    Y, Z = np.meshgrid(y, z, indexing="ij")
    return np.column_stack((np.ones(c.ny * c.nz), Y.ravel(), Z.ravel()))


def yield_at(c, T):
    return c.yield_ambient_pa * (
        1 - (1 - c.hot_yield_fraction) * (T - c.ambient_k) / (c.solidus_limit_k - c.ambient_k)
    )


def section_step(c, basis, T, plastic, accumulated, beta):
    """Uniaxial incremental return map with three zero section resultants."""
    E, H = c.young_pa, c.hardening_pa
    thermal = c.expansion_k_inv * (T - c.ambient_k)
    Y = yield_at(c, T) + H * accumulated
    B = basis
    guess = beta.copy()
    for _ in range(100):
        trial = E * (guess @ B.T - thermal - plastic)
        gamma = np.maximum(0.0, np.abs(trial) - Y) / (E + H)
        stress = trial - E * np.sign(trial) * gamma
        residual = stress @ B
        norm = np.max(np.abs(residual), axis=1) / (c.yield_ambient_pa * B.shape[0])
        if norm.max() < 1e-10:
            return stress, plastic + np.sign(trial) * gamma, accumulated + gamma, guess
        tangent = np.where(gamma > 0, E * H / (E + H), E)
        jac = np.einsum("ij,ja,jb->iab", tangent, B, B)
        step = np.linalg.solve(jac, -residual[..., None])[..., 0]
        damping = np.ones(len(guess))
        for _ in range(18):
            new = guess + damping[:, None] * step
            tr = E * (new @ B.T - thermal - plastic)
            ga = np.maximum(0.0, np.abs(tr) - Y) / (E + H)
            rn = (tr - E * np.sign(tr) * ga) @ B
            accepted = (
                np.linalg.norm(rn, axis=1) <= np.linalg.norm(residual, axis=1) * (1 + 1e-12) + 1e-5
            )
            if accepted.all():
                break
            damping = np.where(accepted, damping, damping * 0.5)
        guess = new
    raise RuntimeError("section equilibrium failed")


def history_descriptors(times, temperature, threshold):
    a, b = temperature[:-1], temperature[1:]
    above_a, above_b = a >= threshold, b >= threshold
    duration = np.zeros_like(a)
    duration[above_a & above_b] = 1.0
    crossing = above_a ^ above_b
    duration[crossing] = (np.maximum(a, b)[crossing] - threshold) / np.abs(b - a)[crossing]
    return temperature.max(axis=0), np.sum(duration * np.diff(times)[:, None, None, None], axis=0)


@dataclass(frozen=True)
class WeldingResult:
    config: WeldingConfig
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    time_s: np.ndarray
    temperature_k: np.ndarray
    axial_stress_pa: np.ndarray
    plastic_strain: np.ndarray
    accumulated_plastic_strain: np.ndarray
    section_beta: np.ndarray
    thermal_step_time_s: np.ndarray
    thermal_pass_id: np.ndarray
    thermal_source_center_m: np.ndarray
    thermal_source_power_w: np.ndarray
    thermal_boundary_temperature_sums_k: np.ndarray
    thermal_boundary_power_w: np.ndarray
    peak_temperature_k: np.ndarray
    above_threshold_s: np.ndarray
    total_energy_j: np.ndarray
    relative_energy_residual: np.ndarray
    peak_native_temperature_k: float

    @property
    def coordinates_m(self):
        return np.stack(
            np.meshgrid(*[(a[:-1] + a[1:]) / 2 for a in self.axes_m], indexing="ij"), axis=-1
        )

    def diagnostics(self):
        c = self.config
        dt = np.diff(self.thermal_step_time_s)
        B = section_basis(c)
        balance = (self.axial_stress_pa.reshape(len(self.time_s), c.nx, -1) @ B) / (
            B.shape[0] * c.yield_ambient_pa
        )
        offset = float(np.abs(self.temperature_k[-1] - c.ambient_k).max())
        return {
            "native_cells": c.nx * c.ny * c.nz,
            "passes": c.passes,
            "thermal_steps": len(dt),
            "mechanical_steps": len(self.time_s) - 1,
            "absorbed_energy_per_pass_j": [
                float(
                    np.sum(
                        dt[self.thermal_pass_id == p]
                        * self.thermal_source_power_w[self.thermal_pass_id == p]
                    )
                )
                for p in range(c.passes)
            ],
            "peak_native_temperature_k": self.peak_native_temperature_k,
            "sampled_peak_temperature_k": float(self.peak_temperature_k.max()),
            "max_above_threshold_s": float(self.above_threshold_s.max()),
            "max_relative_energy_closure": float(np.abs(self.relative_energy_residual).max()),
            "max_normalized_section_resultant": float(np.abs(balance).max()),
            "max_abs_final_section_stress_pa": float(np.abs(self.axial_stress_pa[-1]).max()),
            "max_accumulated_plastic_strain": float(self.accumulated_plastic_strain[-1].max()),
            "max_final_temperature_above_ambient_k": offset,
            "near_ambient_section_residual_eligible": offset <= 10.0,
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_multipass_welding(config: WeldingConfig | None = None):
    c = WeldingConfig() if config is None else config
    if not isinstance(c, WeldingConfig):
        raise TypeError("config must be WeldingConfig")
    axes = axes_for(c)
    dx, dy, dz = [a[1] - a[0] for a in axes]
    capacity = c.density_kg_m3 * c.cp_j_kg_k * dx * dy * dz
    k = c.conductivity_w_m_k
    G = np.array([k * dy * dz / dx, k * dx * dz / dy, k * dx * dy / dz])
    films = np.array(
        [
            c.film_w_m2_k * area / (1 + c.film_w_m2_k * spacing / (2 * k))
            for area, spacing in ((dy * dz, dx), (dx * dz, dy), (dx * dy, dz))
        ]
    )
    stable = c.stability_fraction * capacity / (2 * G.sum() + films.sum())
    T = np.full((c.nx, c.ny, c.nz), c.ambient_k)
    B = section_basis(c)
    ep = np.zeros((c.nx, c.ny * c.nz))
    acc = ep.copy()
    beta = np.zeros((c.nx, 3))
    temps, stress, plast, accum, betas = [T.copy()], [T * 0.0], [T * 0.0], [T * 0.0], [beta.copy()]
    mt, tt = [0.0], [0.0]
    pp, centers, power, boundary_T, boundary_Q = [], [], [], [], []
    energies = [capacity * T.sum()]
    total_in, total_out = [0.0], [0.0]
    peak = float(T.max())
    for start, end, pid in schedule(c):
        interval = c.mechanical_active_step_s if pid >= 0 else c.mechanical_cool_step_s
        count = math.ceil((end - start) / interval)
        mech = np.linspace(start, end, count + 1)
        for a, b in zip(mech[:-1], mech[1:], strict=True):
            dt_limit = min(
                stable, c.thermal_max_step_s, dx / (4 * c.speed_m_s) if pid >= 0 else np.inf
            )
            steps = math.ceil((b - a) / dt_limit)
            if len(tt) + steps > 5000000:
                raise RuntimeError("reference step budget exceeded")
            sub = np.linspace(a, b, steps + 1)
            for t0, t1 in zip(sub[:-1], sub[1:], strict=True):
                dt = t1 - t0
                change = np.zeros_like(T)
                sums, wall = [], []
                for axis, (conductance, film) in enumerate(zip(G, films, strict=True)):
                    left = [slice(None)] * 3
                    right = left.copy()
                    left[axis] = slice(None, -1)
                    right[axis] = slice(1, None)
                    il, ir = tuple(left), tuple(right)
                    q = conductance * (T[il] - T[ir])
                    change[il] -= q
                    change[ir] += q
                    for side in (0, -1):
                        indices = [slice(None)] * 3
                        indices[axis] = side
                        idx = tuple(indices)
                        flux = film * (T[idx] - c.ambient_k)
                        sums.append(float(T[idx].sum()))
                        wall.append(float(flux.sum()))
                        change[idx] -= flux
                if pid >= 0:
                    center = source_position(c, pid, ((t0 + t1) / 2 - start) / (end - start))
                    w = source_weights(
                        axes, center, (c.source_sigma_x_m, c.source_sigma_y_m, c.source_sigma_z_m)
                    )
                    qin = c.absorbed_power_w * w
                    change += qin
                    absorbed = float(qin.sum())
                else:
                    center = np.zeros(3)
                    absorbed = 0.0
                T += dt * change / capacity
                if (
                    not np.isfinite(T).all()
                    or T.min() < c.ambient_k - 1e-8
                    or T.max() >= c.solidus_limit_k
                ):
                    raise RuntimeError("temperature outside solid-state model scope")
                peak = max(peak, float(T.max()))
                pp.append(pid)
                centers.append(center)
                power.append(absorbed)
                boundary_T.append(sums)
                boundary_Q.append(wall)
                tt.append(t1)
                total_in.append(total_in[-1] + dt * absorbed)
                total_out.append(total_out[-1] + dt * sum(wall))
            sigma, ep, acc, beta = section_step(c, B, T.reshape(c.nx, -1), ep, acc, beta)
            temps.append(T.copy())
            stress.append(sigma.reshape(T.shape).copy())
            plast.append(ep.reshape(T.shape).copy())
            accum.append(acc.reshape(T.shape).copy())
            betas.append(beta.copy())
            mt.append(b)
            energies.append(float(capacity * T.sum()))
    mt, tt, Tseries, E = np.asarray(mt), np.asarray(tt), np.asarray(temps), np.asarray(energies)
    ids = np.searchsorted(tt, mt - 1e-10)
    if not np.allclose(tt[ids], mt, rtol=0, atol=1e-8):
        raise RuntimeError("misaligned mechanical snapshots")
    ein, eout = np.asarray(total_in)[ids], np.asarray(total_out)[ids]
    relative = (E - E[0] - ein + eout) / np.maximum(1.0, abs(E[0]) + abs(ein) + abs(eout))
    if np.max(np.abs(relative)) > 1e-9:
        raise RuntimeError("thermal heat balance failed")
    peak_field, above = history_descriptors(mt, Tseries, c.hazard_threshold_k)
    return WeldingResult(
        c,
        axes,
        mt,
        Tseries,
        np.asarray(stress),
        np.asarray(plast),
        np.asarray(accum),
        np.asarray(betas),
        tt,
        np.asarray(pp),
        np.asarray(centers),
        np.asarray(power),
        np.asarray(boundary_T),
        np.asarray(boundary_Q),
        peak_field,
        above,
        E,
        relative,
        peak,
    )
