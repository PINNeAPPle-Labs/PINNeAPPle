"""Civil receding refractory lining: axisymmetric radial-axial FV research.

Piecewise annular axial slices have independently receding surfaces, with
conservative nonmatching-grid axial conduction wherever solid annuli overlap.
A smooth imposed slag-line exposure window varies bath temperature and
chemical activity. Stair-step ledges and axial ends are insulated; neither
a resolved slag flow nor an actual corrosion, fatigue, spalling or life model.
"""

from dataclasses import dataclass

import numpy as np

from .refractory_life import R, RefractoryConfig, heat_capacity


@dataclass(frozen=True)
class RefractoryRZConfig(RefractoryConfig):
    axial_cells: int = 12
    slag_center_fraction: float = 0.65
    slag_sigma_fraction: float = 0.13
    slag_extra_k: float = 80.0
    slag_activity_gain: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if type(self.axial_cells) is not int or not 2 <= self.axial_cells <= 100:
            raise ValueError("axial cells must be integer in [2,100]")
        if not 0 < self.slag_center_fraction < 1 or not 0.03 <= self.slag_sigma_fraction <= 0.5:
            raise ValueError("invalid smooth exposure location/width")
        if (
            min(self.slag_extra_k, self.slag_activity_gain) < 0
            or self.hot_mean_k + self.hot_amplitude_k + self.slag_extra_k > 2100
        ):
            raise ValueError("exposure outside research temperature/activity domain")
        if self.axial_cells * (self.working_cells + self.backing_cells) ** 2 > 2_000_000:
            raise ValueError("nonmatching interface work budget exceeded")


def axial_edges(c):
    return np.linspace(0, c.height_m, c.axial_cells + 1)


def exposure(c):
    """Cell-center Gaussian exposure multiplier (spatially refined, not chemistry)."""
    x = (np.arange(c.axial_cells) + 0.5) / c.axial_cells
    return np.exp(-0.5 * ((x - c.slag_center_fraction) / c.slag_sigma_fraction) ** 2)


def moving_edges(c, inner):
    nw, nb = c.working_cells, c.backing_cells
    inner = np.asarray(inner)
    work = inner[:, None] + (c.interface_m - inner[:, None]) * np.linspace(0, 1, nw + 1)
    back = np.tile(np.linspace(c.interface_m, c.outer_radius_m, nb + 1)[1:], (c.axial_cells, 1))
    return np.concatenate((work, back), axis=1)


def axial_overlap(c, edges):
    """Actual common solid annuli at each axial face, not center-index pairing."""
    lower = edges[:-1]
    upper = edges[1:]
    lo = np.maximum(lower[:, :-1, None], upper[:, None, :-1])
    hi = np.minimum(lower[:, 1:, None], upper[:, None, 1:])
    return np.pi * np.maximum(0.0, hi**2 - lo**2)


def radial_conductances(c, edges):
    dz = c.height_m / c.axial_cells
    k = np.array([c.working_k_w_m_k] * c.working_cells + [c.backing_k_w_m_k] * c.backing_cells)
    mid = (edges[:, :-1] + edges[:, 1:]) / 2
    left = np.log(mid / edges[:, :-1]) / (2 * np.pi * dz * k)
    right = np.log(edges[:, 1:] / mid) / (2 * np.pi * dz * k)
    hotfilm = 1 / (2 * np.pi * dz * edges[:, 0] * c.hot_film_w_m2_k)
    coldfilm = 1 / (2 * np.pi * dz * c.outer_radius_m * c.cold_film_w_m2_k)
    return np.column_stack(
        (
            1 / (left[:, 0] + hotfilm),
            1 / (right[:, :-1] + left[:, 1:]),
            1 / (right[:, -1] + coldfilm),
        )
    ), hotfilm


@dataclass(frozen=True)
class RefractoryRZResult:
    config: RefractoryRZConfig
    time_s: np.ndarray
    inner_radius_m: np.ndarray
    temperature_k: np.ndarray
    energy_by_axial_cell_j: np.ndarray
    step_hot_bulk_k: np.ndarray
    step_hot_surface_k: np.ndarray
    step_boundary_power_w: np.ndarray
    step_axial_power_w: np.ndarray
    step_wear_rate_m_s: np.ndarray
    step_removed_volume_m3: np.ndarray
    step_removed_temperature_k: np.ndarray
    step_removed_energy_j: np.ndarray
    cumulative_hot_in_j: np.ndarray
    cumulative_cold_out_j: np.ndarray
    cumulative_removed_energy_j: np.ndarray
    cumulative_axial_net_in_j: np.ndarray
    relative_energy_residual: np.ndarray
    threshold_observed: np.ndarray
    threshold_observation_time_s: np.ndarray

    @property
    def recession_m(self):
        return self.inner_radius_m - self.config.initial_inner_radius_m

    @property
    def remaining_thickness_m(self):
        return self.config.interface_m - self.inner_radius_m

    def diagnostics(self):
        c = self.config
        return {
            "steps": len(self.time_s) - 1,
            "native_cell_count": c.axial_cells * (c.working_cells + c.backing_cells),
            "final_recession_range_m": [
                float(self.recession_m[-1].min()),
                float(self.recession_m[-1].max()),
            ],
            "final_min_remaining_thickness_m": float(self.remaining_thickness_m[-1].min()),
            "removed_volume_m3": float(self.step_removed_volume_m3.sum()),
            "removed_mass_kg": float(self.step_removed_volume_m3.sum() * c.working_density_kg_m3),
            "removed_sensible_energy_j": float(self.cumulative_removed_energy_j[-1].sum()),
            "hot_energy_j": float(self.cumulative_hot_in_j[-1].sum()),
            "cold_energy_j": float(self.cumulative_cold_out_j[-1].sum()),
            "max_relative_energy_closure": float(np.abs(self.relative_energy_residual).max()),
            "axial_conduction_net_sum_j": float(self.cumulative_axial_net_in_j[-1].sum()),
            "threshold_observed_cells": int(self.threshold_observed.sum()),
            "right_censored_cells": int((~self.threshold_observed).sum()),
            "first_threshold_time_s": float(
                self.threshold_observation_time_s[self.threshold_observed].min()
            )
            if self.threshold_observed.any()
            else None,
            "limitations": __doc__,
            "validated": False,
        }


def solve_refractory_rz(config=None):
    """Split conservative moving annular FV with nonmatching axial shared faces."""
    c = RefractoryRZConfig() if config is None else config
    if not isinstance(c, RefractoryRZConfig):
        raise TypeError("config must be RefractoryRZConfig")
    nz, nw, nb = c.axial_cells, c.working_cells, c.backing_cells
    nr = nw + nb
    dz = c.height_m / nz
    cap = heat_capacity(c)
    k = np.array([c.working_k_w_m_k] * nw + [c.backing_k_w_m_k] * nb)
    ax_coeff = 2 / (1 / k[:, None] + 1 / k[None, :]) / dz
    inner = np.full(nz, c.initial_inner_radius_m)
    edges = moving_edges(c, inner)
    T = np.full((nz, nr), c.initial_temperature_k)
    E = (T * cap * np.pi * dz * np.diff(edges**2, axis=1)).sum(axis=1)
    t = 0.0
    times = [t]
    radii = [inner.copy()]
    temps = [T.copy()]
    energies = [E.copy()]
    bulk = []
    surface = []
    power_hist = []
    axhist = []
    wear_hist = []
    rvhist = []
    rthist = []
    rehist = []
    hot = [np.zeros(nz)]
    cold = [np.zeros(nz)]
    rem = [np.zeros(nz)]
    axcum = [np.zeros(nz)]
    threshold = c.interface_m - c.threshold_remaining_fraction * c.working_thickness_m
    observed = np.zeros(nz, dtype=bool)
    observed_time = np.full(nz, c.duration_s, dtype=float)
    profile = exposure(c)
    low = min(c.initial_temperature_k, c.cold_bulk_k, c.hot_mean_k - c.hot_amplitude_k)
    high = max(c.initial_temperature_k, c.hot_mean_k + c.hot_amplitude_k + c.slag_extra_k)
    work = 0
    while t < c.duration_s:
        work += nz * nr * nr
        if work > 400_000_000:
            raise RuntimeError("explicit moving-grid work budget exhausted")
        V = np.pi * dz * np.diff(edges**2, axis=1)
        G, film = radial_conductances(c, edges)
        bath = (
            c.hot_mean_k
            + c.hot_amplitude_k * np.cos(2 * np.pi * t / c.cycle_s)
            + c.slag_extra_k * profile
        )
        qhot = G[:, 0] * (bath - T[:, 0])
        qcold = G[:, -1] * (T[:, -1] - c.cold_bulk_k)
        surf = bath - qhot * film
        chem = (
            c.chemical_activity
            * (1 + c.slag_activity_gain * profile)
            * c.corrosion_at_ref_m_s
            * np.exp(c.activation_j_mol / R * (1 / c.reference_temperature_k - 1 / surf))
        )
        abrasion = np.full(nz, c.abrasion_index * c.abrasion_rate_m_s)
        speed = chem + abrasion
        if not np.isfinite(speed).all():
            raise RuntimeError("nonfinite recession speed")
        A = axial_overlap(c, edges)
        Ga = A * ax_coeff
        conduct = G[:, :-1] + G[:, 1:]
        conduct[:-1] += Ga.sum(axis=2)
        conduct[1:] += Ga.sum(axis=1)
        dt = min(
            c.duration_s - t,
            c.max_step_s,
            c.cycle_s / 100,
            c.stability_fraction * float((V * cap / conduct).min()),
        )
        if speed.max() > 0:
            dt = min(
                dt, float(np.min(0.25 * np.diff(edges, axis=1)[:, 0][speed > 0] / speed[speed > 0]))
            )
        if dt <= 1e-10 or t + dt == t:
            raise RuntimeError("unresolved native step")
        flux = G[:, 1:-1] * (T[:, :-1] - T[:, 1:])
        radial = np.column_stack((qhot, flux, qcold))
        qax = Ga * (T[:-1, :, None] - T[1:, None, :])
        axial_net = np.zeros_like(T)
        axial_net[:-1] -= qax.sum(axis=2)
        axial_net[1:] += qax.sum(axis=1)
        after = T + dt * (radial[:, :-1] - radial[:, 1:] + axial_net) / (V * cap)
        new_inner = inner + dt * speed
        if np.min(c.interface_m - new_inner) < 0.08 * c.working_thickness_m:
            raise RuntimeError("working lining below supported thickness; no clipping")
        rv = np.pi * dz * (new_inner**2 - inner**2)
        removed = rv * cap[0] * after[:, 0]
        new_edges = moving_edges(c, new_inner)
        lo = np.maximum(new_edges[:, :nw, None], edges[:, None, :nw])
        hi = np.minimum(new_edges[:, 1 : nw + 1, None], edges[:, None, 1 : nw + 1])
        overlap = np.pi * dz * np.maximum(0.0, hi**2 - lo**2)
        newV = np.pi * dz * np.diff(new_edges**2, axis=1)
        if not np.allclose(overlap.sum(axis=2), newV[:, :nw], rtol=1e-10, atol=1e-12):
            raise RuntimeError("moving-grid overlap invalid")
        newT = after.copy()
        newT[:, :nw] = np.einsum("zij,zj->zi", overlap, after[:, :nw]) / newV[:, :nw]
        if not np.isfinite(newT).all() or newT.min() < low - 1e-7 or newT.max() > high + 1e-7:
            raise RuntimeError("temperature envelope failed; no clipping")
        hit = (~observed) & (inner < threshold) & (new_inner >= threshold)
        observed_time[hit] = t + (threshold - inner[hit]) / speed[hit]
        observed |= hit
        t += dt
        inner, edges, T = new_inner, new_edges, newT
        times.append(t)
        radii.append(inner.copy())
        temps.append(T.copy())
        energies.append((T * cap * newV).sum(axis=1))
        bulk.append(bath)
        surface.append(surf)
        power_hist.append(np.column_stack((qhot, qcold)))
        axhist.append(qax.sum(axis=(1, 2)))
        wear_hist.append(np.column_stack((chem, abrasion)))
        rvhist.append(rv)
        rthist.append(after[:, 0].copy())
        rehist.append(removed)
        hot.append(hot[-1] + dt * qhot)
        cold.append(cold[-1] + dt * qcold)
        rem.append(rem[-1] + removed)
        axcum.append(axcum[-1] + dt * axial_net.sum(axis=1))
    E, H, C, L, A = map(np.asarray, (energies, hot, cold, rem, axcum))
    residual = (E - E[0] - H + C + L - A) / np.maximum(
        1.0, np.abs(E[0]) + abs(H) + abs(C) + abs(L) + abs(A)
    )
    if np.max(abs(residual)) > 1e-9:
        raise RuntimeError("per-axial-cell energy ledger failed")
    return RefractoryRZResult(
        c,
        *map(
            np.asarray,
            (
                times,
                radii,
                temps,
                energies,
                bulk,
                surface,
                power_hist,
                axhist,
                wear_hist,
                rvhist,
                rthist,
                rehist,
                hot,
                cold,
                rem,
                axcum,
            ),
        ),
        residual,
        observed,
        observed_time,
    )
