"""Civil multipass deposited-joint reference with conservative latent enthalpy.

A straight parent plate and sequential rectangular filler ribbons activated
as the moving source enters each axial segment. Actual active/inactive FV
geometry, diffusive heat transfer and exposed-surface cooling. No melt flow,
shape evolution beyond prescribed deposition, metallurgy or weld qualification.
Sectional axial plasticity only: active solid fibres with weighted force and
two moment balance, temperature-dependent modulus/yield, stress-free reset on
solidification; no tensor compatibility/contact or mechanical energy feedback.
"""

import math
from dataclasses import dataclass

import numpy as np

from .multipass_welding import WeldingConfig, schedule, source_weights


@dataclass(frozen=True)
class DepositedWeldingConfig(WeldingConfig):
    nx: int = 20
    ny: int = 12
    nz: int = 4
    bead_layers: int = 2
    track_cells: int = 2
    end_cells: int = 2
    bead_height_m: float = 0.0025
    deposition_temperature_k: float = 1450.0
    solidus_limit_k: float = 1690.0
    liquidus_k: float = 1760.0
    latent_heat_j_kg: float = 270000.0
    hot_modulus_fraction: float = 0.12
    source_sigma_x_m: float = 0.005
    source_sigma_y_m: float = 0.004
    source_sigma_z_m: float = 0.0018
    electrical_power_w: float = 2800.0
    film_w_m2_k: float = 65.0
    cooling_s: float = 900.0
    thermal_max_step_s: float = 0.2
    mechanical_active_step_s: float = 0.75
    mechanical_cool_step_s: float = 8.0

    def __post_init__(self):
        super().__post_init__()
        for n in ("bead_layers", "track_cells", "end_cells"):
            if type(getattr(self, n)) is not int or getattr(self, n) < 1:
                raise ValueError("positive integer deposited mesh subdivisions required")
        if (
            self.nx <= 2 * self.end_cells
            or self.ny - self.passes * self.track_cells < 2
            or (self.ny - self.passes * self.track_cells) % 2
        ):
            raise ValueError("mesh must resolve track/margin and symmetric side regions")
        if self.passes * self.pass_spacing_m >= self.width_m:
            raise ValueError("ribbon footprint too wide")
        if not (
            0 < self.bead_height_m <= self.thickness_m
            and self.ambient_k
            <= self.deposition_temperature_k
            < self.solidus_limit_k
            < self.liquidus_k
            <= 2000
            and self.latent_heat_j_kg > 0
            and 0 < self.hot_modulus_fraction <= 1
        ):
            raise ValueError("invalid deposition or enthalpy/mechanics domain")
        if self.nx * self.ny * (self.nz + self.bead_layers) > 100000:
            raise ValueError("native activated cell budget exceeded")


def deposited_axes(c):
    x = np.concatenate(
        (
            np.linspace(0, c.margin_m, c.end_cells + 1),
            np.linspace(c.margin_m, c.length_m - c.margin_m, c.nx - 2 * c.end_cells + 1)[1:],
            np.linspace(c.length_m - c.margin_m, c.length_m, c.end_cells + 1)[1:],
        )
    )
    y0 = (c.width_m - c.passes * c.pass_spacing_m) / 2
    side = (c.ny - c.passes * c.track_cells) // 2
    y = np.concatenate(
        (
            np.linspace(0, y0, side + 1),
            np.linspace(y0, c.width_m - y0, c.passes * c.track_cells + 1)[1:],
            np.linspace(c.width_m - y0, c.width_m, side + 1)[1:],
        )
    )
    z = np.concatenate(
        (
            np.linspace(0, c.thickness_m, c.nz + 1),
            np.linspace(c.thickness_m, c.thickness_m + c.bead_height_m, c.bead_layers + 1)[1:],
        )
    )
    return x, y, z


def activation_times(c, axes):
    # A ribbon segment is deposited when the moving source enters its x-cell.
    # Infinite times mark locations outside the final solid (never activated).
    a = np.full((c.nx, c.ny, c.nz + c.bead_layers), np.inf)
    a[:, :, : c.nz] = 0.0
    x = axes[0]
    side = (c.ny - c.passes * c.track_cells) // 2
    for start, _end, pid in schedule(c):
        if pid < 0:
            continue
        sl = slice(c.end_cells, c.nx - c.end_cells)
        travel = (
            x[sl.start : sl.stop] - c.margin_m
            if pid % 2 == 0
            else c.length_m - c.margin_m - x[sl.start + 1 : sl.stop + 1]
        )
        a[sl, side + pid * c.track_cells : side + (pid + 1) * c.track_cells, c.nz :] = (
            start + travel[:, None, None] / c.speed_m_s
        )
    return a


def phase(c, T):
    return np.clip((T - c.solidus_limit_k) / (c.liquidus_k - c.solidus_limit_k), 0.0, 1.0)


def enthalpy(c, T):
    return c.cp_j_kg_k * T + c.latent_heat_j_kg * phase(c, T)


def temperature(c, H):
    hs = c.cp_j_kg_k * c.solidus_limit_k
    hl = c.cp_j_kg_k * c.liquidus_k + c.latent_heat_j_kg
    return np.where(
        H <= hs,
        H / c.cp_j_kg_k,
        np.where(
            H >= hl,
            (H - c.latent_heat_j_kg) / c.cp_j_kg_k,
            c.solidus_limit_k
            + (H - hs) / (c.cp_j_kg_k + c.latent_heat_j_kg / (c.liquidus_k - c.solidus_limit_k)),
        ),
    )


def thermal_geometry(c, axes):
    dx, dy, dz = map(np.diff, axes)
    volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    k = c.conductivity_w_m_k
    pairs = []
    sides = []
    for i, d in enumerate((dx, dy, dz)):
        shape = [1] * 3
        shape[i] = len(d)
        dc = d.reshape(shape)
        face_area = volume / dc
        h = c.film_w_m2_k
        films = h * face_area / (1 + h * dc / (2 * k))
        il = [slice(None)] * 3
        ir = il.copy()
        il[i] = slice(None, -1)
        ir[i] = slice(1, None)
        il, ir = tuple(il), tuple(ir)
        G = (
            k
            * face_area[il]
            / ((d[:-1] + d[1:]) / 2).reshape([len(d) - 1 if j == i else 1 for j in range(3)])
        )
        pairs.append((il, ir, G, films, i))
        for side in (0, -1):
            idx = [slice(None)] * 3
            idx[i] = side
            sides.append((tuple(idx), films[tuple(idx)]))
    # Bound on any possible conductive/film neighbor configuration.
    rate = np.zeros_like(volume)
    for il, ir, G, F, _ in pairs:
        rate[il] += np.maximum(G, F[il])
        rate[ir] += np.maximum(G, F[ir])
    for idx, F in sides:
        rate[idx] += F
    stable = c.stability_fraction * np.min(c.density_kg_m3 * c.cp_j_kg_k * volume / rate)
    return volume, pairs, sides, stable


def fibre_basis(c, axes):
    y, z = (0.5 * (a[:-1] + a[1:]) for a in axes[1:])
    yy, zz = np.meshgrid(y, z, indexing="ij")
    B = np.column_stack(
        (
            np.ones(yy.size),
            2 * yy.ravel() / c.width_m - 1,
            2 * zz.ravel() / (c.thickness_m + c.bead_height_m) - 1,
        )
    )
    area = (np.diff(axes[1])[:, None] * np.diff(axes[2])[None, :]).ravel()
    return B, area


def fibre_step(c, B, area, T, solid, previous_solid, plastic, acc, free, beta):
    """Weighted sectional incremental plasticity in solid fibres; phase reset."""
    thermal = c.expansion_k_inv * (T - c.ambient_k)
    newly = solid & ~previous_solid
    free = np.where(newly, beta @ B.T - thermal, free)
    plastic = np.where(solid & ~newly, plastic, 0.0)
    acc = np.where(solid & ~newly, acc, 0.0)
    theta = np.clip((T - c.ambient_k) / (c.solidus_limit_k - c.ambient_k), 0.0, 1.0)
    E = c.young_pa * (1 - (1 - c.hot_modulus_fraction) * theta)
    Y = c.yield_ambient_pa * (1 - (1 - c.hot_yield_fraction) * theta) + c.hardening_pa * acc
    guess = beta.copy()
    H = c.hardening_pa

    def evaluate(g):
        trial = E * (g @ B.T - thermal - free - plastic)
        gamma = np.where(solid, np.maximum(0.0, np.abs(trial) - Y) / (E + H), 0.0)
        sigma = np.where(solid, trial - E * np.sign(trial) * gamma, 0.0)
        return trial, gamma, sigma, (sigma * area) @ B

    for _ in range(100):
        trial, gamma, sigma, res = evaluate(guess)
        if np.max(np.abs(res)) / (area.sum() * c.yield_ambient_pa) < 1e-10:
            return sigma, plastic + np.sign(trial) * gamma, acc + gamma, free, guess
        tangent = np.where(solid, np.where(gamma > 0, E * H / (E + H), E), 0.0)
        jac = np.einsum("ij,ja,jb,j->iab", tangent, B, B, area)
        try:
            step = np.linalg.solve(jac, -res[..., None])[..., 0]
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("insufficient solid fibres for section equilibrium") from exc
        damp = np.ones(len(guess))
        for _ in range(20):
            new = guess + damp[:, None] * step
            rn = evaluate(new)[-1]
            accepted = (
                np.linalg.norm(rn, axis=1) <= np.linalg.norm(res, axis=1) * (1 + 1e-12) + 1e-6
            )
            if accepted.all():
                break
            damp = np.where(accepted, damp, damp * 0.5)
        guess = new
    raise RuntimeError("section equilibrium failed")


@dataclass(frozen=True)
class DepositedWeldingResult:
    config: DepositedWeldingConfig
    axes_m: tuple
    activation_time_s: np.ndarray
    time_s: np.ndarray
    temperature_k: np.ndarray
    active: np.ndarray
    axial_stress_pa: np.ndarray
    plastic_strain: np.ndarray
    accumulated_plastic_strain: np.ndarray
    free_strain: np.ndarray
    section_beta: np.ndarray
    reset_reference: np.ndarray
    thermal_step_time_s: np.ndarray
    thermal_pass_id: np.ndarray
    source_center_m: np.ndarray
    source_power_w: np.ndarray
    deposited_mass_kg: np.ndarray
    deposited_energy_j: np.ndarray
    wall_power_w: np.ndarray
    wall_weighted_temperature_w: np.ndarray
    wall_conductance_w_k: np.ndarray
    peak_temperature_k: np.ndarray
    peak_liquid_fraction: np.ndarray
    above_threshold_s: np.ndarray
    total_energy_j: np.ndarray
    relative_energy_residual: np.ndarray

    @property
    def coordinates_m(self):
        return np.stack(
            np.meshgrid(*[(a[:-1] + a[1:]) / 2 for a in self.axes_m], indexing="ij"), axis=-1
        )

    @property
    def cell_volume_m3(self):
        dx, dy, dz = map(np.diff, self.axes_m)
        return dx[:, None, None] * dy[None, :, None] * dz[None, None, :]

    def diagnostics(self):
        c = self.config
        B, area = fibre_basis(c, self.axes_m)
        dt = np.diff(self.thermal_step_time_s)
        resultants = (self.axial_stress_pa.reshape(len(self.time_s), c.nx, -1) * area) @ B
        final_offset = np.max(np.abs(self.temperature_k[-1][self.active[-1]] - c.ambient_k))
        substrate = np.indices(self.active[-1].shape)[2] < c.nz
        hazard = (self.above_threshold_s > 0) & (self.peak_liquid_fraction == 0) & substrate
        return {
            "native_envelope_cells": int(self.active[-1].size),
            "final_active_cells": int(self.active[-1].sum()),
            "thermal_steps": len(dt),
            "mechanical_steps": len(self.time_s) - 1,
            "deposited_mass_kg": float(self.deposited_mass_kg.sum()),
            "deposited_energy_j": float(self.deposited_energy_j.sum()),
            "absorbed_energy_per_pass_j": [
                float(
                    (
                        dt[self.thermal_pass_id == i]
                        * self.source_power_w[self.thermal_pass_id == i]
                    ).sum()
                )
                for i in range(c.passes)
            ],
            "peak_temperature_k": float(self.peak_temperature_k.max()),
            "peak_liquid_fraction": float(self.peak_liquid_fraction.max()),
            "ever_melted_volume_m3": float(
                self.cell_volume_m3[self.peak_liquid_fraction > 0].sum()
            ),
            "subsolidus_parent_exposure_volume_m3": float(self.cell_volume_m3[hazard].sum()),
            "max_above_threshold_s": float(self.above_threshold_s.max()),
            "max_relative_energy_closure": float(abs(self.relative_energy_residual).max()),
            "max_normalized_section_resultant": float(
                abs(resultants).max() / (area.sum() * c.yield_ambient_pa)
            ),
            "max_abs_final_section_stress_pa": float(abs(self.axial_stress_pa[-1]).max()),
            "max_final_temperature_above_ambient_k": float(final_offset),
            "near_ambient_section_residual_eligible": bool(final_offset <= 10.0),
            "limitations": __doc__,
            "validated": False,
        }


def solve_deposited_welding(config=None):
    c = DepositedWeldingConfig() if config is None else config
    if not isinstance(c, DepositedWeldingConfig):
        raise TypeError("config must be DepositedWeldingConfig")
    axes = deposited_axes(c)
    act = activation_times(c, axes)
    volume, pairs, sides, stable = thermal_geometry(c, axes)
    mass = c.density_kg_m3 * volume
    initial = np.zeros(act.shape, dtype=bool)
    initial[:, :, : c.nz] = True
    active = initial.copy()
    T = np.full(act.shape, c.ambient_k)
    H = enthalpy(c, T)
    B, area = fibre_basis(c, axes)
    plastic = np.zeros((c.nx, B.shape[0]))
    acc = plastic.copy()
    free = plastic.copy()
    beta = np.zeros((c.nx, 3))
    solid = initial.reshape(c.nx, -1).copy()
    times = [0.0]
    temps = [T.copy()]
    acthist = [active.copy()]
    stress = [T * 0]
    plast = [T * 0]
    accum = [T * 0]
    freehist = [T * 0]
    betas = [beta.copy()]
    resets = [initial * False]
    tt = [0.0]
    passid = []
    centers = []
    power = []
    depmass = []
    depenergy = []
    wall = []
    wtemp = []
    wconduct = []
    E = [float((mass * H * active).sum())]
    res = [0.0]
    peak = np.where(active, T, 0.0)
    peak_liq = np.zeros_like(T)
    above = np.zeros_like(T)
    inp = out = deposit = 0.0
    work = 0
    # Exact activation events are included in the thermal subdivision.
    events = np.unique(act[np.isfinite(act) & ~initial])
    for start, end, pid in schedule(c):
        interval = c.mechanical_active_step_s if pid >= 0 else c.mechanical_cool_step_s
        mech = np.linspace(start, end, math.ceil((end - start) / interval) + 1)
        for a, b in zip(mech[:-1], mech[1:], strict=True):
            cuts = np.unique(np.r_[a, events[(events > a + 1e-10) & (events < b - 1e-10)], b])
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                cap = min(
                    stable,
                    c.thermal_max_step_s,
                    np.min(np.diff(axes[0])) / (4 * c.speed_m_s) if pid >= 0 else np.inf,
                )
                sub = np.linspace(lo, hi, math.ceil((hi - lo) / cap) + 1)
                for t0, t1 in zip(sub[:-1], sub[1:], strict=True):
                    work += active.size
                    if work > 300_000_000:
                        raise RuntimeError("activated explicit work budget exceeded")
                    dt = t1 - t0
                    new = (~active) & (act <= t0 + 1e-10)
                    H[new] = enthalpy(c, c.deposition_temperature_k)
                    T[new] = c.deposition_temperature_k
                    active |= new
                    added_mass = float(mass[new].sum())
                    added_energy = float((mass[new] * H[new]).sum())
                    # Active-active diffusion; each inactive neighbor exposes the active face.
                    change = np.zeros_like(T)
                    WT = np.zeros(6)
                    WG = np.zeros(6)
                    for il, ir, G, F, i in pairs:
                        mask = active[il] & active[ir]
                        q = G * (T[il] - T[ir]) * mask
                        change[il] -= q
                        change[ir] += q
                        plus = active[il] & ~active[ir]
                        minus = active[ir] & ~active[il]
                        gp = F[il] * plus
                        gm = F[ir] * minus
                        change[il] -= gp * (T[il] - c.ambient_k)
                        change[ir] -= gm * (T[ir] - c.ambient_k)
                        WT[2 * i + 1] += (gp * T[il]).sum()
                        WG[2 * i + 1] += gp.sum()
                        WT[2 * i] += (gm * T[ir]).sum()
                        WG[2 * i] += gm.sum()
                    for i, (idx, F) in enumerate(sides):
                        g = F * active[idx]
                        change[idx] -= g * (T[idx] - c.ambient_k)
                        WT[i] += (g * T[idx]).sum()
                        WG[i] += g.sum()
                    Q = WT - c.ambient_k * WG
                    if pid >= 0:
                        frac = ((t0 + t1) / 2 - start) / (end - start)
                        x = c.margin_m + (c.length_m - 2 * c.margin_m) * (
                            frac if pid % 2 == 0 else 1 - frac
                        )
                        y = c.width_m / 2 + (pid - (c.passes - 1) / 2) * c.pass_spacing_m
                        center = np.array([x, y, axes[2][-1]])
                        w = (
                            source_weights(
                                axes,
                                center,
                                (c.source_sigma_x_m, c.source_sigma_y_m, c.source_sigma_z_m),
                            )
                            * active
                        )
                        if w.sum() <= 0:
                            raise RuntimeError("source has no active cells")
                        qin = c.absorbed_power_w * w / w.sum()
                        change += qin
                        absorbed = float(qin.sum())
                    else:
                        center = np.zeros(3)
                        absorbed = 0.0
                    prior = T.copy()
                    H[active] += dt * change[active] / mass[active]
                    T[active] = temperature(c, H[active])
                    if (
                        not np.isfinite(T).all()
                        or T[active].min() < c.ambient_k - 1e-7
                        or T[active].max() > 2400
                    ):
                        raise RuntimeError(
                            "temperature outside activated reference scope; no clipping"
                        )
                    # A fibre melting even between two mechanical samples loses its old solid reference.
                    solid &= (
                        active & (prior < c.solidus_limit_k) & (T < c.solidus_limit_k)
                    ).reshape(c.nx, -1)
                    peak = np.maximum(peak, np.where(active, np.maximum(prior, T), 0.0))
                    peak_liq = np.maximum(
                        peak_liq, np.where(active, phase(c, np.maximum(prior, T)), 0.0)
                    )
                    ab = (prior >= c.hazard_threshold_k) & active
                    bb = (T >= c.hazard_threshold_k) & active
                    frac = np.zeros_like(T)
                    frac[ab & bb] = 1.0
                    cross = ab ^ bb
                    frac[cross] = (np.maximum(prior, T)[cross] - c.hazard_threshold_k) / np.abs(
                        T - prior
                    )[cross]
                    above += dt * frac
                    tt.append(t1)
                    passid.append(pid)
                    centers.append(center)
                    power.append(absorbed)
                    depmass.append(added_mass)
                    depenergy.append(added_energy)
                    wall.append(Q)
                    wtemp.append(WT)
                    wconduct.append(WG)
                    inp += dt * absorbed
                    out += dt * Q.sum()
                    deposit += added_energy
            newsolid = (active & (T < c.solidus_limit_k)).reshape(c.nx, -1)
            resets.append((newsolid & ~solid).reshape(T.shape).copy())
            sigma, plastic, acc, free, beta = fibre_step(
                c, B, area, T.reshape(c.nx, -1), newsolid, solid, plastic, acc, free, beta
            )
            solid = newsolid
            times.append(b)
            temps.append(T.copy())
            acthist.append(active.copy())
            stress.append(sigma.reshape(T.shape).copy())
            plast.append(plastic.reshape(T.shape).copy())
            accum.append(acc.reshape(T.shape).copy())
            freehist.append(free.reshape(T.shape).copy())
            betas.append(beta.copy())
            E.append(float((mass * H * active).sum()))
            res.append(
                (E[-1] - E[0] - inp - deposit + out)
                / max(1.0, abs(E[0]) + abs(inp) + abs(deposit) + abs(out))
            )
    if not np.array_equal(active, np.isfinite(act)) or max(abs(np.array(res))) > 1e-9:
        raise RuntimeError("activation or thermal ledger failed")
    return DepositedWeldingResult(
        c,
        axes,
        act,
        *map(
            np.asarray,
            (
                times,
                temps,
                acthist,
                stress,
                plast,
                accum,
                freehist,
                betas,
                resets,
                tt,
                passid,
                centers,
                power,
                depmass,
                depenergy,
                wall,
                wtemp,
                wconduct,
                peak,
                peak_liq,
                above,
                E,
                res,
            ),
        ),
    )
