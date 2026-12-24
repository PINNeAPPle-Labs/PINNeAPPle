"""Civil cyclic machining monitoring reference: FV thermal, wear and sensors."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

R = 8.31446261815324
CHANNELS = ("insert_sensor_k", "holder_sensor_k", "cutting_force_n", "cutting_power_w")
LIMITATIONS = (
    "Civil generic fixed homogeneous 1-D insert with lumped holder and synthetic observations. "
    "Prescribed cutting/normal-force and heat partition; no chip/contact mechanics, coating, cutting "
    "edge geometry evolution, chatter, breakage, calibrated wear coefficients or measured sensors. "
    "Illustrative threshold/censoring, not actual tool life or machine settings."
)


@dataclass(frozen=True)
class MachiningWearConfig:
    thickness_m: float = 0.006
    width_m: float = 0.012
    height_m: float = 0.009
    cells: int = 14
    conductivity_w_m_k: float = 45.0
    capacity_j_m3_k: float = 3.2e6
    holder_capacity_j_k: float = 18.0
    contact_resistance_k_w: float = 1.1
    holder_cooling_w_k: float = 0.11
    insert_side_film_w_m2_k: float = 80.0
    cut_face_film_w_m2_k: float = 110.0
    idle_face_film_w_m2_k: float = 500.0
    ambient_k: float = 300.0
    cutting_force_n: float = 230.0
    normal_force_ratio: float = 1.25
    sliding_speed_m_s: float = 1.8
    tool_heat_fraction: float = 0.18
    wear_force_gain: float = 0.25
    wear_force_scale_m: float = 0.0001
    contact_fraction: float = 0.12
    hardness_pa: float = 14.0e9
    wear_coefficient_ref: float = 2.0e-5
    activation_j_mol: float = 20000.0
    wear_reference_temperature_k: float = 420.0
    wear_threshold_m: float = 0.00005
    cycles: int = 10
    cut_s: float = 16.0
    idle_s: float = 10.0
    step_s: float = 0.25

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("finite configuration required")
        if (
            type(self.cells) is not int
            or not 2 <= self.cells <= 1000
            or type(self.cycles) is not int
            or not 1 <= self.cycles <= 10000
        ):
            raise ValueError("invalid cell or cycle count")
        positives = (
            "thickness_m",
            "width_m",
            "height_m",
            "conductivity_w_m_k",
            "capacity_j_m3_k",
            "holder_capacity_j_k",
            "contact_resistance_k_w",
            "hardness_pa",
            "wear_force_scale_m",
            "wear_threshold_m",
            "cut_s",
            "idle_s",
            "step_s",
        )
        if any(getattr(self, n) <= 0 for n in positives):
            raise ValueError("positive geometry/material/time inputs required")
        nonnegative = (
            "holder_cooling_w_k",
            "insert_side_film_w_m2_k",
            "cut_face_film_w_m2_k",
            "idle_face_film_w_m2_k",
            "cutting_force_n",
            "normal_force_ratio",
            "sliding_speed_m_s",
            "wear_force_gain",
            "wear_coefficient_ref",
            "activation_j_mol",
        )
        if any(getattr(self, n) < 0 for n in nonnegative):
            raise ValueError("negative force, wear or heat-transfer parameter")
        if not 0 <= self.tool_heat_fraction <= 1 or not 0 < self.contact_fraction <= 1:
            raise ValueError("fractions outside allowed domain")
        if not 250 <= self.ambient_k <= 700 or not 250 <= self.wear_reference_temperature_k <= 1200:
            raise ValueError("temperature outside declared research domain")
        if self.wear_threshold_m >= 0.08 * self.thickness_m:
            raise ValueError("wear threshold exceeds fixed-geometry scope")
        if (
            self.cycles
            * (math.ceil(self.cut_s / self.step_s) + math.ceil(self.idle_s / self.step_s))
            * self.cells
            > 20_000_000
        ):
            raise ValueError("native solver work budget exceeded")

    @property
    def area_m2(self):
        return self.width_m * self.height_m

    @property
    def duration_s(self):
        return self.cycles * (self.cut_s + self.idle_s)

    @property
    def contact_area_m2(self):
        return self.area_m2 * self.contact_fraction


def cutting_load(c, wear, active):
    """Illustrative quasistatic force amplification by equivalent wear depth."""
    force = (
        c.cutting_force_n * (1 + c.wear_force_gain * wear / c.wear_force_scale_m) if active else 0.0
    )
    return force, force * c.sliding_speed_m_s


def wear_velocity(c, force, surface_k, active):
    """Temperature-activated Archard-equivalent length per unit time."""
    if not active:
        return 0.0
    coefficient = c.wear_coefficient_ref * np.exp(
        c.activation_j_mol / R * (1 / c.wear_reference_temperature_k - 1 / surface_k)
    )
    return float(
        coefficient
        * c.normal_force_ratio
        * force
        * c.sliding_speed_m_s
        / (c.hardness_pa * c.contact_area_m2)
    )


def _conductances(c, active):
    dx = c.thickness_m / c.cells
    A = c.area_m2
    G = c.conductivity_w_m_k * A / dx
    Ghalf = 2 * G
    hface = (c.cut_face_film_w_m2_k if active else c.idle_face_film_w_m2_k) * A
    face_eff = hface * Ghalf / (hface + Ghalf)
    input_factor = Ghalf / (hface + Ghalf)
    contact = 1 / (1 / Ghalf + c.contact_resistance_k_w)
    side = c.insert_side_film_w_m2_k * 2 * (c.width_m + c.height_m) * dx
    capacity = np.r_[np.full(c.cells, c.capacity_j_m3_k * A * dx), c.holder_capacity_j_k]
    edges = np.r_[np.full(c.cells - 1, G), contact]
    ambient_coeff = np.r_[face_eff + side, np.full(c.cells - 1, side), c.holder_cooling_w_k]
    return capacity, edges, ambient_coeff, Ghalf, hface, input_factor, side


@dataclass(frozen=True)
class MachiningWearResult:
    config: MachiningWearConfig
    time_s: np.ndarray
    insert_temperature_k: np.ndarray
    holder_temperature_k: np.ndarray
    wear_depth_m: np.ndarray
    cutting: np.ndarray
    cycle_index: np.ndarray
    step_force_n: np.ndarray
    step_cut_power_w: np.ndarray
    step_tool_heat_w: np.ndarray
    step_surface_k: np.ndarray
    step_wear_velocity_m_s: np.ndarray
    step_heat_out_w: np.ndarray
    total_energy_j: np.ndarray
    relative_energy_residual: np.ndarray
    threshold_time_s: float | None

    @property
    def coordinates_m(self):
        edges = np.linspace(0, self.config.thickness_m, self.config.cells + 1)
        return 0.5 * (edges[:-1] + edges[1:])

    def diagnostics(self):
        dt = np.diff(self.time_s)
        return {
            "steps": len(dt),
            "cycles": self.config.cycles,
            "cutting_time_s": float(dt[self.cutting].sum()),
            "mechanical_cutting_energy_j": float(dt @ self.step_cut_power_w),
            "tool_heat_input_j": float(dt @ self.step_tool_heat_w),
            "heat_removed_j": dict(
                zip(("face", "sides", "holder"), (dt @ self.step_heat_out_w).tolist(), strict=True)
            ),
            "peak_surface_temperature_k": float(self.step_surface_k.max()),
            "peak_insert_temperature_k": float(self.insert_temperature_k.max()),
            "final_wear_depth_m": float(self.wear_depth_m[-1]),
            "threshold_time_s": self.threshold_time_s,
            "right_censored": self.threshold_time_s is None,
            "observed_until_s": float(self.time_s[-1]),
            "max_relative_energy_closure": float(np.abs(self.relative_energy_residual).max()),
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_machining_wear(config: MachiningWearConfig | None = None):
    """Backward Euler conservative thermal network + monotone causal wear.

    Tool heat = fraction * force(previous wear) * relative speed. The
    new-state thermal fluxes close storage; wear uses that surface temperature
    and previous load. Cycle transitions are exact; threshold crossing
    is interpolated within the accepted wear step. No changing geometry.
    """
    c = MachiningWearConfig() if config is None else config
    if not isinstance(c, MachiningWearConfig):
        raise TypeError("config must be MachiningWearConfig")
    T = np.full(c.cells + 1, c.ambient_k)
    wear = 0.0
    times, history, wear_history = [0.0], [T.copy()], [0.0]
    cut, cycleids, forces, powers, heats, surfaces, rates, losses = [], [], [], [], [], [], [], []
    cap = _conductances(c, True)[0]
    energy = [float(cap @ T)]
    cumulative_in, cumulative_out = 0.0, 0.0
    residual = [0.0]
    crossing = None
    for cycle in range(c.cycles):
        for active, duration in ((True, c.cut_s), (False, c.idle_s)):
            count = math.ceil(duration / c.step_s)
            dt = duration / count
            capacity, G, ambient_coeff, Ghalf, hface, input_factor, side = _conductances(c, active)
            diag = capacity / dt + ambient_coeff + np.r_[G, 0.0] + np.r_[0.0, G]
            bands = np.zeros((3, c.cells + 1))
            bands[1] = diag
            bands[0, 1:] = -G
            bands[2, :-1] = -G
            start = cycle * (c.cut_s + c.idle_s) + (0.0 if active else c.cut_s)
            for j in range(count):
                force, power = cutting_load(c, wear, active)
                heat = power * c.tool_heat_fraction
                rhs = capacity / dt * T + ambient_coeff * c.ambient_k
                rhs[0] += input_factor * heat
                T_new = solve_banded((1, 1), bands, rhs)
                surf = (Ghalf * T_new[0] + hface * c.ambient_k + heat) / (Ghalf + hface)
                qout = np.array(
                    [
                        hface * (surf - c.ambient_k),
                        side * np.sum(T_new[:-1] - c.ambient_k),
                        c.holder_cooling_w_k * (T_new[-1] - c.ambient_k),
                    ]
                )
                speed = wear_velocity(c, force, surf, active)
                w_new = wear + speed * dt
                if (
                    not np.isfinite(T_new).all()
                    or not math.isfinite(w_new)
                    or surf > 1500.0
                    or T_new.min() < c.ambient_k - 1e-8
                ):
                    raise RuntimeError("native thermal/wear state outside research scope")
                if w_new > 0.08 * c.thickness_m:
                    raise RuntimeError("fixed insert geometry no longer applicable")
                if crossing is None and wear < c.wear_threshold_m <= w_new:
                    crossing = times[-1] + (c.wear_threshold_m - wear) / speed
                T, wear = T_new, w_new
                times.append(start + (j + 1) * dt)
                history.append(T.copy())
                wear_history.append(wear)
                cut.append(active)
                cycleids.append(cycle)
                forces.append(force)
                powers.append(power)
                heats.append(heat)
                surfaces.append(surf)
                rates.append(speed)
                losses.append(qout)
                cumulative_in += dt * heat
                cumulative_out += dt * float(qout.sum())
                energy.append(float(capacity @ T))
                residual.append(
                    (energy[-1] - energy[0] - cumulative_in + cumulative_out)
                    / max(1.0, abs(energy[0]) + abs(cumulative_in) + abs(cumulative_out))
                )
    if max(abs(x) for x in residual) > 1e-9:
        raise RuntimeError("native tool thermal closure failed")
    h = np.asarray(history)
    return MachiningWearResult(
        c,
        np.asarray(times),
        h[:, :-1],
        h[:, -1],
        np.asarray(wear_history),
        np.asarray(cut),
        np.asarray(cycleids),
        np.asarray(forces),
        np.asarray(powers),
        np.asarray(heats),
        np.asarray(surfaces),
        np.asarray(rates),
        np.asarray(losses),
        np.asarray(energy),
        np.asarray(residual),
        crossing,
    )


def synthetic_observations(
    result: MachiningWearResult, *, seed=2027, every_steps=4, missing_probability=0.08
):
    """Noisy synthetic channels; explicit masks and causal timestamps.

    Force/power describe the completed previous interval. Thermal data
    are measured at its end. No latent wear or threshold outcome is included.
    """
    if (
        type(seed) is not int
        or seed < 0
        or type(every_steps) is not int
        or every_steps < 1
        or not 0 <= missing_probability < 1
    ):
        raise ValueError("invalid synthetic observation options")
    idx = np.arange(1, len(result.time_s), every_steps)
    rng = np.random.default_rng(seed)
    actual = np.column_stack(
        (
            result.insert_temperature_k[idx, 1],
            result.holder_temperature_k[idx],
            result.step_force_n[idx - 1],
            result.step_cut_power_w[idx - 1],
        )
    )
    noisy = actual + rng.normal(0.0, np.array([1.5, 1.0, 4.0, 7.0]), size=actual.shape)
    valid = rng.random(actual.shape) >= missing_probability
    return {
        "time_s": result.time_s[idx],
        "channels": np.array(CHANNELS),
        "values": np.where(valid, noisy, 0.0),
        "observed": valid,
        "cutting": result.cutting[idx - 1],
        "cycle_index": result.cycle_index[idx - 1],
    }


def causal_prefix(observation, end_s):
    """Return only measured features whose timestamp is <= inference cutoff."""
    if not math.isfinite(end_s):
        raise ValueError("finite inference cutoff required")
    mask = np.asarray(observation["time_s"]) <= end_s
    keys = ("time_s", "values", "observed", "cutting", "cycle_index")
    return {
        "channels": np.asarray(observation["channels"]).copy(),
        **{key: np.asarray(observation[key])[mask].copy() for key in keys},
    }
