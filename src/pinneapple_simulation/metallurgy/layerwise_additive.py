"""Civilian layered thermal coupon, finite-volume enthalpy and moving laser.

Prelaid layers activate as complete planes before each alternating scan; model
does not simulate powder motion, fluid melt pool, evaporation, consolidation,
residual stress, cracks or calibrated LPBF. Illustrative thermal properties.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf

LIMITATIONS = (
    "Coupon-scale 3-D conservative enthalpy FV of prelaid layers, layerwise "
    "activation and alternating Gaussian scan, illustrative constant substrate/deposit "
    "properties. No powder spreading, consolidation, fluid flow, radiation/evaporation, "
    "porosity, cracking, microstructure, residual stress or qualified machine settings."
)


@dataclass(frozen=True)
class AdditiveConfig:
    length_m: float = 0.010
    width_m: float = 0.0035
    layer_height_m: float = 0.0004
    layers: int = 2
    substrate_layers: int = 3
    nx: int = 16
    ny: int = 8
    density_kg_m3: float = 7800.0
    heat_capacity_j_kgk: float = 600.0
    substrate_conductivity_w_mk: float = 30.0
    deposit_conductivity_w_mk: float = 7.0
    latent_heat_j_kg: float = 260000.0
    solidus_k: float = 1600.0
    liquidus_k: float = 1700.0
    initial_k: float = 450.0
    feed_k: float = 550.0
    ambient_k: float = 300.0
    laser_power_w: float = 400.0
    absorptivity: float = 0.4
    spot_radius_m: float = 0.00065
    scan_speed_m_s: float = 0.055
    interlayer_dwell_s: float = 0.035
    final_cool_s: float = 0.10
    exposed_film_w_m2k: float = 35.0
    base_film_w_m2k: float = 1200.0
    stability_factor: float = 0.75
    maximum_temperature_k: float = 3000.0

    def __post_init__(self):
        v = np.array(list(self.__dict__.values()), float)
        counts = (self.layers, self.substrate_layers, self.nx, self.ny)
        if not np.isfinite(v).all() or min(v) <= 0 or not all(isinstance(x, int) for x in counts):
            raise ValueError("positive finite parameters and integer counts required")
        if not (
            1 <= self.layers <= 8
            and min(counts[1:]) >= 2
            and self.nx <= 64
            and self.ny <= 64
            and 0 < self.absorptivity <= 1
            and 0 < self.stability_factor <= 0.9
            and self.ambient_k <= min(self.initial_k, self.feed_k)
            and max(self.initial_k, self.feed_k)
            < self.solidus_k
            < self.liquidus_k
            < self.maximum_temperature_k
            and self.spot_radius_m < self.width_m / 2
        ):
            raise ValueError("outside declared coupon model domain")

    @property
    def shape(self):
        return self.nx, self.ny, self.substrate_layers + self.layers

    @property
    def axes(self):
        return (
            np.linspace(0.0, self.length_m, self.nx + 1),
            np.linspace(-self.width_m / 2, self.width_m / 2, self.ny + 1),
            np.arange(self.shape[2] + 1) * self.layer_height_m,
        )

    @property
    def spacing(self):
        return np.array([self.length_m / self.nx, self.width_m / self.ny, self.layer_height_m])

    @property
    def volume(self):
        return float(np.prod(self.spacing))

    def liquid(self, T):
        return np.clip(
            (np.asarray(T) - self.solidus_k) / (self.liquidus_k - self.solidus_k), 0.0, 1.0
        )

    def enthalpy(self, T):
        """Volumetric sensible (0 K reference) + latent enthalpy, J/m3."""
        return self.density_kg_m3 * (
            self.heat_capacity_j_kgk * np.asarray(T) + self.latent_heat_j_kg * self.liquid(T)
        )

    def temperature(self, H):
        H = np.asarray(H) / self.density_kg_m3
        cp = self.heat_capacity_j_kgk
        hs = cp * self.solidus_k
        hl = cp * self.liquidus_k + self.latent_heat_j_kg
        mush = (H + self.latent_heat_j_kg * self.solidus_k / (self.liquidus_k - self.solidus_k)) / (
            cp + self.latent_heat_j_kg / (self.liquidus_k - self.solidus_k)
        )
        return np.where(H <= hs, H / cp, np.where(H >= hl, (H - self.latent_heat_j_kg) / cp, mush))


def active_layers(c, count):
    if not c.substrate_layers <= count <= c.shape[2]:
        raise ValueError("invalid active layer count")
    return np.broadcast_to(np.arange(c.shape[2])[None, None, :] < count, c.shape)


def gaussian_face_power(c, xy):
    """Exact area integral of a unit-integral Gaussian over each XY cell."""
    x, y, _ = c.axes
    scale = np.sqrt(2) / c.spot_radius_m
    px = 0.5 * np.diff(erf(scale * (x - xy[0])))
    py = 0.5 * np.diff(erf(scale * (y - xy[1])))
    return c.absorptivity * c.laser_power_w * np.outer(px, py)


def thermal_rate(c, T, count, xy=None):
    """Conservative conduction and exposed convection rates in W/cell."""
    active = active_layers(c, count)
    safe = np.where(active, T, c.ambient_k)
    conductivity = np.broadcast_to(
        np.where(
            np.arange(c.shape[2]) < c.substrate_layers,
            c.substrate_conductivity_w_mk,
            c.deposit_conductivity_w_mk,
        )[None, None, :],
        c.shape,
    )
    rate = np.zeros(c.shape)
    loss = 0.0
    dx = c.spacing
    for axis in range(3):
        left = [slice(None)] * 3
        right = list(left)
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left = tuple(left)
        right = tuple(right)
        k = (
            2
            * conductivity[left]
            * conductivity[right]
            / (conductivity[left] + conductivity[right])
        )
        face = c.volume / dx[axis]
        flow = k * face / dx[axis] * (safe[left] - safe[right]) * (active[left] & active[right])
        rate[left] -= flow
        rate[right] += flow
        if axis < 2:
            for side in (0, -1):
                b = [slice(None)] * 3
                b[axis] = side
                b = tuple(b)
                out = c.exposed_film_w_m2k * face * (safe[b] - c.ambient_k) * active[b]
                rate[b] -= out
                loss += float(out.sum())
        else:
            low = (slice(None), slice(None), 0)
            high = (slice(None), slice(None), count - 1)
            for b, h in ((low, c.base_film_w_m2k), (high, c.exposed_film_w_m2k)):
                out = h * face * (safe[b] - c.ambient_k)
                rate[b] -= out
                loss += float(out.sum())
    power = 0.0
    if xy is not None:
        q = gaussian_face_power(c, xy)
        rate[:, :, count - 1] += q
        power = float(q.sum())
    return rate, power, loss


def stable_step(c):
    dx = c.spacing
    # Conservative upper bound on each cell's total linear heat conductance.
    k = max(c.substrate_conductivity_w_mk, c.deposit_conductivity_w_mk)
    conductance = 2 * k * c.volume * np.sum(1 / dx**2) + 2 * max(
        c.exposed_film_w_m2k, c.base_film_w_m2k
    ) * c.volume * np.sum(1 / dx)
    return c.stability_factor * c.density_kg_m3 * c.heat_capacity_j_kgk * c.volume / conductance


@dataclass(frozen=True)
class AdditiveResult:
    time_s: np.ndarray
    active_count: np.ndarray
    temperature_k: np.ndarray
    enthalpy_j_m3: np.ndarray
    laser_xy_m: np.ndarray
    absorbed_power_w: np.ndarray
    boundary_loss_w: np.ndarray
    activation_energy_j: np.ndarray
    cumulative_absorbed_j: np.ndarray
    cumulative_loss_j: np.ndarray
    cumulative_activation_j: np.ndarray
    inventory_j: np.ndarray

    def diagnostics(self, c):
        residual = (
            self.inventory_j
            - self.inventory_j[0]
            - self.cumulative_activation_j
            - self.cumulative_absorbed_j
            + self.cumulative_loss_j
        )
        scale = np.maximum(
            1.0, self.inventory_j[0] + self.cumulative_activation_j + self.cumulative_absorbed_j
        )
        return {
            "max_relative_energy_residual": float(np.max(abs(residual / scale))),
            "peak_temperature_k": float(np.nanmax(self.temperature_k)),
            "peak_liquid_fraction": float(np.nanmax(c.liquid(self.temperature_k))),
            "deposited_sensible_energy_j": float(self.cumulative_activation_j[-1]),
            "absorbed_energy_j": float(self.cumulative_absorbed_j[-1]),
        }


def solve_layerwise_additive(c: AdditiveConfig):
    """Event-aligned explicit enthalpy FV; all saved frames are actual solver steps."""
    dt_max = stable_step(c)
    duration = c.layers * (c.length_m / c.scan_speed_m_s + c.interlayer_dwell_s) + c.final_cool_s
    if duration / dt_max > 10000:
        raise ValueError("bounded coupon time budget exceeded")
    count = c.substrate_layers
    H = np.zeros(c.shape)
    H[:, :, :count] = c.enthalpy(c.initial_k)
    T = np.where(active_layers(c, count), c.initial_k, np.nan)
    history = [T.copy()]
    enthalpy = [H.copy()]
    times = [0.0]
    counts = [count]
    coords = [[np.nan, np.nan]]
    powers = [0.0]
    losses = [0.0]
    activation = [0.0]
    e_abs = [0.0]
    e_loss = [0.0]
    e_add = [0.0]
    inventory = [float(H.sum() * c.volume)]

    def segment(length, scan, layer=None):
        nonlocal H, T, count
        deposited = 0.0
        if layer is not None:
            count += 1
            H[:, :, count - 1] = c.enthalpy(c.feed_k)
            T[:, :, count - 1] = c.feed_k
            deposited = c.nx * c.ny * c.volume * c.enthalpy(c.feed_k)
        n = int(np.ceil(length / dt_max))
        dt = length / n
        active = active_layers(c, count)
        for i in range(n):
            fraction = (i + 0.5) / n
            xy = (
                (c.length_m * (fraction if layer % 2 == 0 else 1 - fraction), 0.0) if scan else None
            )
            rate, power, loss = thermal_rate(c, T, count, xy)
            H = H + dt * rate / c.volume
            T = np.where(active, c.temperature(H), np.nan)
            if (
                not np.isfinite(T[active]).all()
                or T[active].min() < c.ambient_k - 1e-8
                or T[active].max() > c.maximum_temperature_k
            ):
                raise RuntimeError("thermal state outside declared material temperature range")
            add = deposited if i == 0 else 0.0
            times.append(times[-1] + dt)
            counts.append(count)
            history.append(T.copy())
            enthalpy.append(H.copy())
            coords.append(xy if xy is not None else [np.nan, np.nan])
            powers.append(power)
            losses.append(loss)
            activation.append(add)
            e_abs.append(e_abs[-1] + dt * power)
            e_loss.append(e_loss[-1] + dt * loss)
            e_add.append(e_add[-1] + add)
            inventory.append(float(H.sum() * c.volume))

    for layer in range(c.layers):
        segment(c.length_m / c.scan_speed_m_s, True, layer)
        segment(c.interlayer_dwell_s, False)
    segment(c.final_cool_s, False)
    r = AdditiveResult(
        *map(
            np.asarray,
            (
                times,
                counts,
                history,
                enthalpy,
                coords,
                powers,
                losses,
                activation,
                e_abs,
                e_loss,
                e_add,
                inventory,
            ),
        )
    )
    if r.diagnostics(c)["max_relative_energy_residual"] > 1e-11:
        raise RuntimeError("native additive enthalpy ledger failed")
    return r
