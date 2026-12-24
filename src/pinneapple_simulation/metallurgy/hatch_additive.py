"""Conservative 3-D civil coupon enthalpy FV with hatch-segment activation.

A block of feed material becomes thermally active immediately before the laser
crosses that physical segment. Layers, tracks and segments are invariant under
spatial refinement; no powder flow, fluid melt pool, densification, evaporation,
radiation, cracking, residual stress or calibrated process qualification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf

SCOPE = (
    "Civil 3-D hatch/segment activation, graded substrate and layer-resolved finite-volume enthalpy. "
    "Idealized pre-positioned feed segments, illustrative effective conductivity, prescribed laser absorption, "
    "convection/base films, equilibrium mushy fraction. No powder transport, melt flow, consolidation, "
    "evaporation, radiation, residual stress, morphology or industrial qualification."
)


@dataclass(frozen=True)
class HatchConfig:
    length_m: float = 0.008
    width_m: float = 0.0032
    layer_height_m: float = 0.0004
    substrate_height_m: float = 0.0012
    layers: int = 2
    tracks: int = 2
    segments: int = 4
    cells_per_segment: int = 4
    cells_per_track: int = 4
    layer_cells: int = 2
    substrate_cells: int = 6
    substrate_grade: float = 1.5
    density_kg_m3: float = 7800.0
    cp_j_kgk: float = 600.0
    substrate_k_w_mk: float = 30.0
    deposit_k_w_mk: float = 9.0
    latent_j_kg: float = 260000.0
    solidus_k: float = 1600.0
    liquidus_k: float = 1700.0
    ambient_k: float = 300.0
    initial_k: float = 450.0
    feed_k: float = 550.0
    laser_power_w: float = 450.0
    absorptivity: float = 0.4
    spot_radius_m: float = 0.00065
    scan_speed_m_s: float = 0.075
    turn_dwell_s: float = 0.01
    layer_dwell_s: float = 0.03
    final_cool_s: float = 0.10
    film_w_m2k: float = 35.0
    base_film_w_m2k: float = 1200.0
    stability_factor: float = 0.7
    max_step_s: float = 0.002
    max_temperature_k: float = 3300.0

    def __post_init__(self):
        v = np.asarray(list(self.__dict__.values()), float)
        counts = (
            self.layers,
            self.tracks,
            self.segments,
            self.cells_per_segment,
            self.cells_per_track,
            self.layer_cells,
            self.substrate_cells,
        )
        if not np.isfinite(v).all() or min(v) <= 0 or any(type(x) is not int for x in counts):
            raise ValueError("positive finite values and integer cell/event counts required")
        if not (
            1 <= self.layers <= 4
            and 1 <= self.tracks <= 4
            and 2 <= self.segments <= 8
            and 1 <= self.cells_per_segment <= 8
            and 1 <= self.cells_per_track <= 8
            and 1 <= self.layer_cells <= 4
            and 2 <= self.substrate_cells <= 12
            and 1 <= self.substrate_grade <= 3
            and 0 < self.absorptivity <= 1
            and 0 < self.stability_factor <= 0.9
            and self.ambient_k
            <= min(self.initial_k, self.feed_k)
            < self.solidus_k
            < self.liquidus_k
            < self.max_temperature_k
            and max(self.initial_k, self.feed_k) < self.solidus_k
            and self.spot_radius_m < self.width_m / 2
        ):
            raise ValueError("outside declared hatch coupon domain")

    @property
    def axes(self):
        # Graded substrate cells shrink toward the deposition surface; fixed
        # substrate and deposit extents are independent of refinement.
        weights = self.substrate_grade ** np.linspace(1.0, 0.0, self.substrate_cells)
        sub = np.r_[0.0, np.cumsum(weights / weights.sum() * self.substrate_height_m)]
        sub[-1] = self.substrate_height_m
        return (
            np.linspace(0, self.length_m, self.segments * self.cells_per_segment + 1),
            np.linspace(
                -self.width_m / 2, self.width_m / 2, self.tracks * self.cells_per_track + 1
            ),
            np.r_[
                sub,
                self.substrate_height_m
                + np.arange(1, self.layers * self.layer_cells + 1)
                * self.layer_height_m
                / self.layer_cells,
            ],
        )

    @property
    def shape(self):
        return tuple(len(a) - 1 for a in self.axes)

    @property
    def volume(self):
        x, y, z = (np.diff(a) for a in self.axes)
        return x[:, None, None] * y[None, :, None] * z[None, None, :]

    def liquid(self, T):
        return np.clip(
            (np.asarray(T) - self.solidus_k) / (self.liquidus_k - self.solidus_k), 0.0, 1.0
        )

    def enthalpy(self, T):
        return self.density_kg_m3 * (
            self.cp_j_kgk * (np.asarray(T) - self.ambient_k) + self.latent_j_kg * self.liquid(T)
        )

    def temperature(self, H):
        h = np.asarray(H) / self.density_kg_m3
        cp = self.cp_j_kgk
        low = cp * (self.solidus_k - self.ambient_k)
        high = cp * (self.liquidus_k - self.ambient_k) + self.latent_j_kg
        mush = (h - low) / (
            cp + self.latent_j_kg / (self.liquidus_k - self.solidus_k)
        ) + self.solidus_k
        return np.where(
            h <= low,
            self.ambient_k + h / cp,
            np.where(h >= high, self.ambient_k + (h - self.latent_j_kg) / cp, mush),
        )


def event_plan(c):
    """Fixed physical block activation and serpentine track order; no laser on during turns."""
    dx = c.length_m / c.segments
    dy = c.width_m / c.tracks
    result = []
    for layer in range(c.layers):
        for track in range(c.tracks):
            row = track if layer % 2 == 0 else c.tracks - 1 - track
            direction = 1 if (layer * c.tracks + track) % 2 == 0 else -1
            order = range(c.segments) if direction == 1 else range(c.segments - 1, -1, -1)
            for block in order:
                xa = dx * (block if direction == 1 else block + 1)
                xb = dx * (block + 1 if direction == 1 else block)
                y = -c.width_m / 2 + dy * (row + 0.5)
                result.append((layer, row, block, dx / c.scan_speed_m_s, xa, xb, y))
            if track < c.tracks - 1:
                result.append((-1, -1, -1, c.turn_dwell_s, np.nan, np.nan, np.nan))
        result.append((-1, -1, -1, c.layer_dwell_s, np.nan, np.nan, np.nan))
    result.append((-1, -1, -1, c.final_cool_s, np.nan, np.nan, np.nan))
    return result


def initial_active(c):
    a = np.zeros(c.shape, bool)
    a[:, :, : c.substrate_cells] = True
    return a


def block_slice(c, layer, row, block):
    return (
        slice(block * c.cells_per_segment, (block + 1) * c.cells_per_segment),
        slice(row * c.cells_per_track, (row + 1) * c.cells_per_track),
        slice(
            c.substrate_cells + layer * c.layer_cells,
            c.substrate_cells + (layer + 1) * c.layer_cells,
        ),
    )


def _axis_arrays(c):
    widths = [np.diff(a) for a in c.axes]
    shape = c.shape
    k = np.broadcast_to(
        np.where(np.arange(shape[2]) < c.substrate_cells, c.substrate_k_w_mk, c.deposit_k_w_mk)[
            None, None, :
        ],
        shape,
    )
    widths_full = [
        np.broadcast_to(d.reshape(tuple(len(d) if j == i else 1 for j in range(3))), shape)
        for i, d in enumerate(widths)
    ]
    faces = [c.volume / d for d in widths_full]
    return k, widths_full, faces


def stable_step(c):
    k = max(c.substrate_k_w_mk, c.deposit_k_w_mk)
    d = np.array([np.diff(a).min() for a in c.axes])
    h = max(c.film_w_m2k, c.base_film_w_m2k)
    # Worst possible face spacing, including newly exposed internal faces.
    return min(
        c.max_step_s,
        c.stability_factor
        * c.density_kg_m3
        * c.cp_j_kgk
        / (2 * k * np.sum(1 / d**2) + 2 * h * np.sum(1 / d)),
    )


def rate(c, T, active, xy):
    safe = np.where(active, T, c.ambient_k)
    k, ds, faces = _axis_arrays(c)
    rhs = np.zeros(c.shape)
    loss = 0.0
    area = 0.0
    area_base = 0.0
    for axis in range(3):
        left = [slice(None)] * 3
        r = left.copy()
        left[axis] = slice(None, -1)
        r[axis] = slice(1, None)
        left = tuple(left)
        r = tuple(r)
        conduct = faces[axis][left] / (0.5 * ds[axis][left] / k[left] + 0.5 * ds[axis][r] / k[r])
        q = conduct * (safe[left] - safe[r]) * (active[left] & active[r])
        rhs[left] -= q
        rhs[r] += q
        # Newly exposed vertical and horizontal internal faces adjacent to inactive volume.
        for inside, outside in ((left, r), (r, left)):
            edge = active[inside] & ~active[outside]
            a = faces[axis][inside] * edge
            out = c.film_w_m2k * a * (safe[inside] - c.ambient_k)
            rhs[inside] -= out
            loss += out.sum()
            area += a.sum()
        for side in (0, -1):
            idx = [slice(None)] * 3
            idx[axis] = side
            idx = tuple(idx)
            a = faces[axis][idx] * active[idx]
            is_base = axis == 2 and side == 0
            h = c.base_film_w_m2k if is_base else c.film_w_m2k
            out = h * a * (safe[idx] - c.ambient_k)
            rhs[idx] -= out
            loss += out.sum()
            if is_base:
                area_base += a.sum()
            else:
                area += a.sum()
    power = 0.0
    if np.isfinite(xy).all():
        x, y, _ = c.axes
        gx = 0.5 * np.diff(erf(np.sqrt(2) * (x - xy[0]) / c.spot_radius_m))
        gy = 0.5 * np.diff(erf(np.sqrt(2) * (y - xy[1]) / c.spot_radius_m))
        q = c.absorptivity * c.laser_power_w * np.outer(gx, gy)
        top = np.max(np.where(active, np.arange(c.shape[2])[None, None, :], -1), axis=2)
        ix, iy = np.indices(top.shape)
        rhs[ix, iy, top] += q
        power = q.sum()
    return rhs, float(power), float(loss), float(area), float(area_base)


@dataclass(frozen=True)
class HatchResult:
    time_s: np.ndarray
    event_id: np.ndarray
    temperature_k: np.ndarray
    enthalpy_j_m3: np.ndarray
    laser_xy_m: np.ndarray
    absorbed_w: np.ndarray
    loss_w: np.ndarray
    activation_j: np.ndarray
    deposited_kg: np.ndarray
    exposed_area_m2: np.ndarray
    base_area_m2: np.ndarray

    def diagnostics(self, c):
        T = self.temperature_k
        H = self.enthalpy_j_m3
        V = c.volume
        active = np.isfinite(T)
        mass = c.density_kg_m3 * (active * V).sum((1, 2, 3))
        inventory = (H * V).sum((1, 2, 3))
        sens = (np.where(active, T - c.ambient_k, 0) * c.density_kg_m3 * c.cp_j_kgk * V).sum(
            (1, 2, 3)
        )
        latent = (np.where(active, c.liquid(T), 0) * c.density_kg_m3 * c.latent_j_kg * V).sum(
            (1, 2, 3)
        )
        absorbed = float(np.diff(self.time_s) @ self.absorbed_w[1:])
        loss = float(np.diff(self.time_s) @ self.loss_w[1:])
        balance = (
            inventory
            - inventory[0]
            - np.cumsum(self.activation_j)
            - np.r_[0.0, np.cumsum(np.diff(self.time_s) * (self.absorbed_w[1:] - self.loss_w[1:]))]
        )
        total_added = float(self.activation_j.sum())
        denom = max(inventory[0] + total_added + absorbed, 1.0)
        liquid = np.where(active, c.liquid(T), 0.0)
        return dict(
            energy_residual=float(np.max(abs(balance)) / denom),
            enthalpy_partition_residual=float(np.max(abs(inventory - sens - latent)) / denom),
            mass_residual=float(
                np.max(abs(mass - mass[0] - np.cumsum(self.deposited_kg))) / mass[-1]
            ),
            deposited_mass_kg=float(mass[-1] - mass[0]),
            peak_temperature_k=float(np.nanmax(T)),
            final_mean_temperature_k=float((T[-1] * V).sum() / V.sum()),
            peak_liquid_fraction=float(liquid.max()),
            maximum_liquid_volume_m3=float(np.max((liquid * V).sum((1, 2, 3)))),
            ever_liquid_volume_m3=float(((liquid.max(0) > 0) * V).sum()),
            peak_latent_j=float(latent.max()),
            final_latent_j=float(latent[-1]),
            absorbed_energy_j=absorbed,
            loss_energy_j=loss,
            deposited_sensible_j=total_added,
            peak_exposed_area_m2=float(self.exposed_area_m2.max()),
            exposed_area_time_m2s=float(np.diff(self.time_s) @ self.exposed_area_m2[1:]),
        )


def solve_hatch(c):
    active = initial_active(c)
    V = c.volume
    H = np.where(active, c.enthalpy(c.initial_k), 0.0)
    T = np.where(active, c.initial_k, np.nan)
    times = [0.0]
    events = [-1]
    temps = [T.copy()]
    enthalpies = [H.copy()]
    positions = [[np.nan, np.nan]]
    powers = [0.0]
    losses = [0.0]
    adds = [0.0]
    mass = [0.0]
    _, _, _, a0, b0 = rate(c, T, active, np.array([np.nan, np.nan]))
    areas = [a0]
    bases = [b0]
    step = stable_step(c)
    plan = event_plan(c)
    if sum(int(np.ceil(e[3] / step)) for e in plan) * np.prod(c.shape) > 12_000_000:
        raise ValueError("bounded native history budget exceeded")
    for event, (layer, row, block, duration, xa, xb, y) in enumerate(plan):
        added = 0.0
        kg = 0.0
        if layer >= 0:
            sl = block_slice(c, layer, row, block)
            if np.any(active[sl]):
                raise ValueError("duplicate activation")
            active[sl] = True
            H[sl] = c.enthalpy(c.feed_k)
            T[sl] = c.feed_k
            added = float((H[sl] * V[sl]).sum())
            kg = float(c.density_kg_m3 * V[sl].sum())
        n = int(np.ceil(duration / step))
        dt = duration / n
        for j in range(n):
            xy = np.array([xa + (xb - xa) * (j + 0.5) / n, y])
            rhs, p, heat_loss, area, base = rate(c, T, active, xy)
            H += dt * rhs / V
            T = np.where(active, c.temperature(H), np.nan)
            if (
                not np.isfinite(T[active]).all()
                or T[active].min() < c.ambient_k - 1e-8
                or T[active].max() > c.max_temperature_k
            ):
                raise ValueError("native hatch temperature admission failed")
            times.append(times[-1] + dt)
            events.append(event)
            temps.append(T.copy())
            enthalpies.append(H.copy())
            positions.append(xy)
            powers.append(p)
            losses.append(heat_loss)
            adds.append(added if j == 0 else 0.0)
            mass.append(kg if j == 0 else 0.0)
            areas.append(area)
            bases.append(base)
    if not active.all():
        raise ValueError("incomplete deposition")
    result = HatchResult(
        *(
            np.asarray(x)
            for x in (
                times,
                events,
                temps,
                enthalpies,
                positions,
                powers,
                losses,
                adds,
                mass,
                areas,
                bases,
            )
        )
    )
    d = result.diagnostics(c)
    if max(d["energy_residual"], d["enthalpy_partition_residual"], d["mass_residual"]) > 1e-10:
        raise ValueError("native mass/enthalpy admission failed")
    return result
