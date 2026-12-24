"""Civil refractory working-lining recession with conservative radial heat transport.

A straight unit-height annular segment, working layer plus stationary backing.
A prescribed cyclic bath exchanges heat with the receding inner surface.
Illustrative Arrhenius recession and abrasion laws remove working material.
The removed material carries its actual sensible enthalpy. No plant calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

R = 8.31446261815324
LIMITATIONS = (
    "Axisymmetric radial straight lining segment, uniform circumferential and axial wear; "
    "two constant-property solid layers and imposed cyclic bath/ambient films. "
    "Effective Arrhenius corrosion and imposed abrasion are illustrative, not dissolution "
    "chemistry, slag shear, penetration, fracture, spalling, fatigue calibration, "
    "mechanical shell integrity, measured refractory life or a service/safety recommendation."
)


@dataclass(frozen=True)
class RefractoryConfig:
    initial_inner_radius_m: float = 1.5
    working_thickness_m: float = 0.14
    backing_thickness_m: float = 0.09
    height_m: float = 1.0
    working_cells: int = 12
    backing_cells: int = 6
    working_k_w_m_k: float = 2.8
    backing_k_w_m_k: float = 1.4
    working_capacity_j_m3_k: float = 2.4e6
    backing_capacity_j_m3_k: float = 1.8e6
    working_density_kg_m3: float = 2800.0
    hot_film_w_m2_k: float = 180.0
    cold_film_w_m2_k: float = 15.0
    hot_mean_k: float = 1550.0
    hot_amplitude_k: float = 200.0
    cycle_s: float = 3600.0
    cold_bulk_k: float = 320.0
    initial_temperature_k: float = 500.0
    corrosion_at_ref_m_s: float = 8.0e-7
    activation_j_mol: float = 65000.0
    reference_temperature_k: float = 1500.0
    chemical_activity: float = 1.0
    abrasion_rate_m_s: float = 2.0e-7
    abrasion_index: float = 1.0
    threshold_remaining_fraction: float = 0.85
    duration_s: float = 21600.0
    max_step_s: float = 10.0
    stability_fraction: float = 0.8

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("finite configuration required")
        for n in ("working_cells", "backing_cells"):
            if type(getattr(self, n)) is not int or not 2 <= getattr(self, n) <= 500:
                raise ValueError("radial cell counts must be integers in [2,500]")
        positive = (
            "initial_inner_radius_m",
            "working_thickness_m",
            "backing_thickness_m",
            "height_m",
            "working_k_w_m_k",
            "backing_k_w_m_k",
            "working_capacity_j_m3_k",
            "backing_capacity_j_m3_k",
            "working_density_kg_m3",
            "hot_film_w_m2_k",
            "cold_film_w_m2_k",
            "cycle_s",
            "duration_s",
            "max_step_s",
        )
        if any(getattr(self, n) <= 0 for n in positive):
            raise ValueError("positive geometry, material, films, duration and time step required")
        nonnegative = (
            "hot_amplitude_k",
            "corrosion_at_ref_m_s",
            "activation_j_mol",
            "chemical_activity",
            "abrasion_rate_m_s",
            "abrasion_index",
        )
        if any(getattr(self, n) < 0 for n in nonnegative):
            raise ValueError("negative exposure or wear parameter")
        if (
            not 0.1 <= self.threshold_remaining_fraction < 1.0
            or not 0 < self.stability_fraction <= 1.0
        ):
            raise ValueError("threshold fraction and stability factor outside domain")
        if not (
            250.0
            <= self.cold_bulk_k
            <= self.hot_mean_k - self.hot_amplitude_k
            <= self.hot_mean_k + self.hot_amplitude_k
            <= 2100.0
            and 250.0 <= self.initial_temperature_k <= 2100.0
            and 250.0 <= self.reference_temperature_k <= 2100.0
        ):
            raise ValueError("temperature outside declared research domain")

    @property
    def interface_m(self):
        return self.initial_inner_radius_m + self.working_thickness_m

    @property
    def outer_radius_m(self):
        return self.interface_m + self.backing_thickness_m


def radial_edges(c, inner):
    """Evolving uniform working radial grid, fixed uniform backing grid."""
    return np.concatenate(
        (
            np.linspace(inner, c.interface_m, c.working_cells + 1),
            np.linspace(c.interface_m, c.outer_radius_m, c.backing_cells + 1)[1:],
        )
    )


def cell_volumes(c, edges):
    return np.pi * c.height_m * np.diff(edges**2)


def conductances(c, edges):
    """Exact logarithmic radial half-cell resistances plus films in series."""
    mid = 0.5 * (edges[:-1] + edges[1:])
    ks = np.concatenate(
        (np.full(c.working_cells, c.working_k_w_m_k), np.full(c.backing_cells, c.backing_k_w_m_k))
    )
    factor = 2 * np.pi * c.height_m
    inner_log = np.log(mid[0] / edges[0]) / (factor * ks[0])
    outer_log = np.log(edges[-1] / mid[-1]) / (factor * ks[-1])
    hot_film = 1 / (factor * edges[0] * c.hot_film_w_m2_k)
    cold_film = 1 / (factor * edges[-1] * c.cold_film_w_m2_k)
    interior = 1 / (
        np.log(edges[1:-1] / mid[:-1]) / (factor * ks[:-1])
        + np.log(mid[1:] / edges[1:-1]) / (factor * ks[1:])
    )
    return np.concatenate(
        ([1 / (hot_film + inner_log)], interior, [1 / (cold_film + outer_log)])
    ), hot_film


def heat_capacity(c):
    return np.concatenate(
        (
            np.full(c.working_cells, c.working_capacity_j_m3_k),
            np.full(c.backing_cells, c.backing_capacity_j_m3_k),
        )
    )


def bath_temperature(c, t):
    return c.hot_mean_k + c.hot_amplitude_k * np.cos(2 * np.pi * t / c.cycle_s)


def corrosion_speed(c, surface_t):
    return (
        c.chemical_activity
        * c.corrosion_at_ref_m_s
        * np.exp(c.activation_j_mol / R * (1 / c.reference_temperature_k - 1 / surface_t))
    )


def remap_working(c, old, new, T_after):
    """Exact annular-overlap remap of cell-constant sensible enthalpy.

    No interpolation or fabricated field values; each new cell averages its
    actual surviving previous-cell volume, conserving total retained energy.
    """
    n = c.working_cells
    lo = np.maximum(new[:n, None], old[None, :n])
    hi = np.minimum(new[1 : n + 1, None], old[None, 1 : n + 1])
    overlap = np.pi * c.height_m * np.maximum(0.0, hi**2 - lo**2)
    volume = cell_volumes(c, new)[:n]
    if not np.allclose(overlap.sum(axis=1), volume, atol=1e-12, rtol=1e-11):
        raise RuntimeError("receding mesh overlap invalid")
    result = T_after.copy()
    result[:n] = overlap @ T_after[:n] / volume
    return result


@dataclass(frozen=True)
class RefractoryResult:
    config: RefractoryConfig
    time_s: np.ndarray
    inner_radius_m: np.ndarray
    temperature_k: np.ndarray
    energy_j: np.ndarray
    step_hot_bulk_k: np.ndarray
    step_hot_surface_k: np.ndarray
    step_boundary_power_w: np.ndarray
    step_wear_rate_m_s: np.ndarray
    step_removed_volume_m3: np.ndarray
    step_removed_temperature_k: np.ndarray
    step_removed_energy_j: np.ndarray
    cumulative_hot_in_j: np.ndarray
    cumulative_cold_out_j: np.ndarray
    cumulative_removed_energy_j: np.ndarray
    relative_energy_residual: np.ndarray
    threshold_time_s: float | None

    @property
    def recession_m(self):
        return self.inner_radius_m - self.config.initial_inner_radius_m

    @property
    def remaining_thickness_m(self):
        return self.config.interface_m - self.inner_radius_m

    def diagnostics(self):
        return {
            "steps": len(self.time_s) - 1,
            "final_recession_m": float(self.recession_m[-1]),
            "final_remaining_thickness_m": float(self.remaining_thickness_m[-1]),
            "threshold_remaining_m": self.config.threshold_remaining_fraction
            * self.config.working_thickness_m,
            "threshold_time_s": self.threshold_time_s,
            "right_censored": self.threshold_time_s is None,
            "observed_until_s": float(self.time_s[-1]),
            "removed_volume_m3": float(self.step_removed_volume_m3.sum()),
            "removed_mass_kg": float(
                self.step_removed_volume_m3.sum() * self.config.working_density_kg_m3
            ),
            "removed_sensible_energy_j": float(self.cumulative_removed_energy_j[-1]),
            "max_relative_energy_closure": float(np.abs(self.relative_energy_residual).max()),
            "hot_surface_temperature_excursion_k": float(
                np.abs(np.diff(self.step_hot_surface_k)).sum()
            ),
            "thermal_excursion_note": "Total hot-face temperature path variation, not a spalling or fatigue life law.",
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_refractory_life(config: RefractoryConfig | None = None):
    """Conservative split step: heat transport, recession, material remap."""
    c = RefractoryConfig() if config is None else config
    if not isinstance(c, RefractoryConfig):
        raise TypeError("config must be RefractoryConfig")
    C = heat_capacity(c)
    inner = c.initial_inner_radius_m
    edges = radial_edges(c, inner)
    t = 0.0
    T = np.full(len(C), c.initial_temperature_k)
    E0 = float((C * cell_volumes(c, edges)) @ T)
    times, radii, states, energies = [0.0], [inner], [T.copy()], [E0]
    bulk, surface, powers, rates, volumes, removed_t, removed_e = [], [], [], [], [], [], []
    hot, cold, removal = [0.0], [0.0], [0.0]
    threshold_radius = c.interface_m - c.threshold_remaining_fraction * c.working_thickness_m
    threshold = None
    lo = min(c.cold_bulk_k, c.initial_temperature_k, c.hot_mean_k - c.hot_amplitude_k)
    hi = max(c.initial_temperature_k, c.hot_mean_k + c.hot_amplitude_k)
    while t < c.duration_s:
        if len(times) > 1_000_000:
            raise RuntimeError("explicit recession work budget exhausted")
        V = cell_volumes(c, edges)
        G, film = conductances(c, edges)
        hot_bulk = float(bath_temperature(c, t))
        qhot = G[0] * (hot_bulk - T[0])
        qcold = G[-1] * (T[-1] - c.cold_bulk_k)
        surf = hot_bulk - qhot * film
        vchem = float(corrosion_speed(c, surf))
        vabr = c.abrasion_index * c.abrasion_rate_m_s
        wear = vchem + vabr
        if not math.isfinite(wear):
            raise RuntimeError("invalid recession speed")
        # At most one quarter of the working cell thickness is removed; the
        # removed energy is then exactly from the first hot control volume.
        dt = min(
            c.duration_s - t,
            c.max_step_s,
            c.cycle_s / 100,
            c.stability_fraction * float(np.min(C * V / (G[:-1] + G[1:]))),
        )
        if wear > 0:
            dt = min(dt, 0.25 * (edges[1] - edges[0]) / wear)
        if dt <= 1e-10 or t + dt == t:
            raise RuntimeError("unresolved native time step")
        flux = G[1:-1] * (T[:-1] - T[1:])
        face = np.concatenate(([qhot], flux, [qcold]))
        T_after = T + dt * (face[:-1] - face[1:]) / (C * V)
        new_inner = inner + dt * wear
        # Fail closed before consuming the backing; do not model a breached
        # refractory layer by clipping it to a convenient remaining thickness.
        if c.interface_m - new_inner < 0.08 * c.working_thickness_m:
            raise RuntimeError(
                "working lining below supported thickness, model no longer applicable"
            )
        removed_volume = np.pi * c.height_m * (new_inner**2 - inner**2)
        removed_energy = removed_volume * C[0] * T_after[0]
        new_edges = radial_edges(c, new_inner)
        T_new = remap_working(c, edges, new_edges, T_after) if new_inner > inner else T_after
        if not np.isfinite(T_new).all() or T_new.min() < lo - 1e-7 or T_new.max() > hi + 1e-7:
            raise RuntimeError("temperature envelope failed; no clipping or fallback")
        if threshold is None and inner < threshold_radius <= new_inner:
            threshold = t + (threshold_radius - inner) / wear
        t += dt
        inner, edges, T = new_inner, new_edges, T_new
        times.append(t)
        radii.append(inner)
        states.append(T.copy())
        energies.append(float((C * cell_volumes(c, edges)) @ T))
        bulk.append(hot_bulk)
        surface.append(surf)
        powers.append((qhot, qcold))
        rates.append((vchem, vabr))
        volumes.append(removed_volume)
        removed_t.append(T_after[0])
        removed_e.append(removed_energy)
        hot.append(hot[-1] + dt * qhot)
        cold.append(cold[-1] + dt * qcold)
        removal.append(removal[-1] + removed_energy)
    E, ih, oc, er = map(np.asarray, (energies, hot, cold, removal))
    relative = (E - E0 - ih + oc + er) / np.maximum(
        1.0, abs(E0) + np.abs(ih) + np.abs(oc) + np.abs(er)
    )
    if np.max(np.abs(relative)) > 1e-9:
        raise RuntimeError("native energy closure failed")
    return RefractoryResult(
        c,
        *map(
            np.asarray,
            (
                times,
                radii,
                states,
                energies,
                bulk,
                surface,
                powers,
                rates,
                volumes,
                removed_t,
                removed_e,
                hot,
                cold,
                removal,
            ),
        ),
        relative,
        threshold,
    )
