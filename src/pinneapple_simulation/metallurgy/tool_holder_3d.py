"""Civil localized tool-insert/holder 3-D FV, variable duty and local equivalent wear.

Prescribed rectangular insert and larger solid holder, conforming seating
footprint, area-specific thermal resistance, corner heat patch. Backward
Euler cell energy and paired contact flux, local Arrhenius-Archard depth on
the patch, fixed geometry within wear limit. No chip formation, machining
settings, fracture, coating, calibrated wear or measured sensor claim.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized

from .machining_wear import CHANNELS, MachiningWearConfig, R


@dataclass(frozen=True)
class ToolHolderConfig(MachiningWearConfig):
    cells: int = 10
    width_cells: int = 8
    height_cells: int = 6
    patch_width_cells: int = 2
    patch_height_cells: int = 2
    holder_cells: int = 10
    holder_side_cells: int = 2
    holder_length_m: float = 0.025
    holder_width_ratio: float = 1.5
    holder_height_ratio: float = 1.5
    holder_k_w_m_k: float = 35.0
    grading: float = 0.35
    duty_modulation: float = 0.15
    load_modulation: float = 0.10
    holder_cooling_back_only: bool = False
    tool_heat_fraction: float = 0.12

    def __post_init__(self):
        super().__post_init__()
        for n in (
            "width_cells",
            "height_cells",
            "patch_width_cells",
            "patch_height_cells",
            "holder_cells",
            "holder_side_cells",
        ):
            if type(getattr(self, n)) is not int or getattr(self, n) < 1:
                raise ValueError("positive mesh counts required")
        if not (
            1 <= self.patch_width_cells < self.width_cells
            and 1 <= self.patch_height_cells < self.height_cells
            and self.holder_cells >= 2
            and self.holder_length_m > 0
            and self.holder_k_w_m_k > 0
            and 1 <= self.holder_width_ratio <= 3
            and 1 <= self.holder_height_ratio <= 3
            and 0 <= self.grading <= 0.8
            and 0 <= self.duty_modulation < 1
            and self.cut_s * (1 + self.duty_modulation) < self.cut_s + self.idle_s
            and 0 <= self.load_modulation <= 0.8
        ):
            raise ValueError("invalid insert/holder geometry or duty")
        nh = (
            self.holder_cells
            * (self.width_cells + 2 * self.holder_side_cells)
            * (self.height_cells + 2 * self.holder_side_cells)
        )
        if nh + self.cells * self.width_cells * self.height_cells > 10000:
            raise ValueError("thermal cell budget exceeded")

    @property
    def holder_volume_m3(self):
        return (
            self.holder_length_m
            * self.width_m
            * self.holder_width_ratio
            * self.height_m
            * self.holder_height_ratio
        )

    @property
    def contact_resistivity_m2_k_w(self):
        # Prescribed total seating contact resistance converted to area-specific.
        return self.contact_resistance_k_w * self.area_m2


def tool_axes(c):
    u = np.linspace(0, 1, c.cells + 1)
    x = c.thickness_m * (u - c.grading * np.sin(np.pi * u) / np.pi)

    def patch_axis(length, n, npch):
        if c.contact_fraction == 1:
            return np.linspace(-length / 2, length / 2, n + 1)
        edge = length * (0.5 - math.sqrt(c.contact_fraction))
        return np.r_[
            np.linspace(-length / 2, edge, n - npch, endpoint=False),
            np.linspace(edge, length / 2, npch + 1),
        ]

    y = patch_axis(c.width_m, c.width_cells, c.patch_width_cells)
    z = patch_axis(c.height_m, c.height_cells, c.patch_height_cells)

    def extended(ax, ratio):
        if ratio == 1:
            return ax.copy(), 0
        n = c.holder_side_cells
        outer = ax[-1] * ratio
        return np.r_[
            np.linspace(-outer, ax[0], n, endpoint=False), ax, np.linspace(ax[-1], outer, n + 1)[1:]
        ], n

    yh, iy = extended(y, c.holder_width_ratio)
    zh, iz = extended(z, c.holder_height_ratio)
    v = np.linspace(0, 1, c.holder_cells + 1)
    xh = c.thickness_m + c.holder_length_m * (v - c.grading * np.sin(np.pi * v) / np.pi)
    return (x, y, z), (xh, yh, zh), iy, iz


def cut_intervals(c):
    out = []
    for i in range(c.cycles):
        start = i * (c.cut_s + c.idle_s)
        duration = c.cut_s * (1 + c.duty_modulation * np.sin(2 * np.pi * i / c.cycles))
        out.extend(
            [
                (start, start + duration, True, i),
                (start + duration, start + c.cut_s + c.idle_s, False, i),
            ]
        )
    return out


def cell_geometry(axes):
    d = list(map(np.diff, axes))
    shape = tuple(len(x) for x in d)
    dr = [x.reshape([len(x) if i == j else 1 for i in range(3)]) for j, x in enumerate(d)]
    vol = dr[0] * dr[1] * dr[2]
    return d, shape, dr, vol


def patch_area(c, axes):
    y, z = axes[1:]
    width = c.width_m * math.sqrt(c.contact_fraction)
    height = c.height_m * math.sqrt(c.contact_fraction)
    dy = np.maximum(0.0, np.minimum(y[1:], y[-1]) - np.maximum(y[:-1], y[-1] - width))
    dz = np.maximum(0.0, np.minimum(z[1:], z[-1]) - np.maximum(z[:-1], z[-1] - height))
    # Avoid floating-point sliver contact at an exactly aligned patch boundary.
    dy = np.where(dy < 1e-12, 0.0, dy)
    dz = np.where(dz < 1e-12, 0.0, dz)
    return dy[:, None] * dz[None, :]


def network(c, ia, ha, iy, iz, active):
    di, si, dri, vi = cell_geometry(ia)
    dh, sh, drh, vh = cell_geometry(ha)
    ni = vi.size
    nh = vh.size
    insert_ids = np.arange(ni).reshape(si)
    holder_ids = ni + np.arange(nh).reshape(sh)
    cap = np.r_[c.capacity_j_m3_k * vi.ravel(), c.holder_capacity_j_k * vh.ravel() / vh.sum()]
    diag = np.zeros(ni + nh)
    rows = []
    cols = []
    values = []

    def pair(i, j, g):
        i, j, g = np.broadcast_arrays(i, j, g)
        i = i.ravel()
        j = j.ravel()
        g = g.ravel()
        np.add.at(diag, i, g)
        np.add.at(diag, j, g)
        rows.extend((i, j))
        cols.extend((j, i))
        values.extend((-g, -g))

    for inds, d, dr, v, k in (
        (insert_ids, di, dri, vi, c.conductivity_w_m_k),
        (holder_ids, dh, drh, vh, c.holder_k_w_m_k),
    ):
        for axis in range(3):
            left = [slice(None)] * 3
            right = left.copy()
            left[axis] = slice(None, -1)
            right[axis] = slice(1, None)
            il, ir = tuple(left), tuple(right)
            distance = ((d[axis][:-1] + d[axis][1:]) / 2).reshape(
                [len(d[axis]) - 1 if a == axis else 1 for a in range(3)]
            )
            g = k * (v / dr[axis])[il] / distance
            pair(inds[il], inds[ir], g)
    contact_area = di[1][:, None] * di[2][None, :]
    Gcontact = contact_area / (
        di[0][-1] / (2 * c.conductivity_w_m_k)
        + c.contact_resistivity_m2_k_w
        + dh[0][0] / (2 * c.holder_k_w_m_k)
    )
    js = holder_ids[0, iy : iy + c.width_cells, iz : iz + c.height_cells]
    pair(insert_ids[-1], js, Gcontact)
    ambient = np.zeros(ni + nh)
    groups = np.zeros((3, ni + nh))

    def film(group, ids, area, spacing, k, h):
        conduct = h * area / (1 + h * spacing / (2 * k))
        np.add.at(groups[group], ids.ravel(), conduct.ravel())

    front_area = contact_area
    gh = 2 * c.conductivity_w_m_k * front_area / di[0][0]
    hface = (c.cut_face_film_w_m2_k if active else c.idle_face_film_w_m2_k) * front_area
    face_eff = hface * gh / (hface + gh)
    groups[0, insert_ids[0].ravel()] = face_eff.ravel()
    for axis in (1, 2):
        for side in (0, -1):
            idx = [slice(None)] * 3
            idx[axis] = side
            idx = tuple(idx)
            film(
                1,
                insert_ids[idx],
                (vi / dri[axis])[idx],
                di[axis][side],
                c.conductivity_w_m_k,
                c.insert_side_film_w_m2_k,
            )
    # Holder film distributed over actual exposed surface, excluding contact patch.
    exposed_area = (
        dh[1].sum() * dh[2].sum()
        if c.holder_cooling_back_only
        else 2 * (dh[0].sum() * dh[1].sum() + dh[0].sum() * dh[2].sum() + dh[1].sum() * dh[2].sum())
        - c.area_m2
    )
    hholder = c.holder_cooling_w_k / exposed_area
    for axis in range(3):
        for side in (0, -1):
            if c.holder_cooling_back_only and not (axis == 0 and side == -1):
                continue
            idx = [slice(None)] * 3
            idx[axis] = side
            idx = tuple(idx)
            area = (vh / drh[axis])[idx].copy()
            if axis == 0 and side == 0:
                area[iy : iy + c.width_cells, iz : iz + c.height_cells] = 0.0
            film(2, holder_ids[idx], area, dh[axis][side], c.holder_k_w_m_k, hholder)
    ambient = groups.sum(axis=0)
    diag += ambient
    m = len(diag)
    K = coo_matrix(
        (
            np.concatenate([diag, *values]),
            (np.concatenate([np.arange(m), *rows]), np.concatenate([np.arange(m), *cols])),
        ),
        shape=(m, m),
    ).tocsc()
    return cap, K, ambient, groups, gh, hface, Gcontact, insert_ids, holder_ids, js


@dataclass(frozen=True)
class ToolHolderResult:
    config: ToolHolderConfig
    insert_axes_m: tuple
    holder_axes_m: tuple
    time_s: np.ndarray
    insert_temperature_k: np.ndarray
    holder_temperature_k: np.ndarray
    local_wear_depth_m: np.ndarray
    cutting: np.ndarray
    cycle_index: np.ndarray
    step_force_n: np.ndarray
    step_cut_power_w: np.ndarray
    step_tool_heat_w: np.ndarray
    step_surface_k: np.ndarray
    step_wear_velocity_m_s: np.ndarray
    step_heat_out_w: np.ndarray
    step_contact_power_w: np.ndarray
    total_energy_j: np.ndarray
    relative_energy_residual: np.ndarray
    threshold_observed: np.ndarray
    threshold_observation_time_s: np.ndarray
    patch_area_m2: np.ndarray

    @property
    def wear_depth_m(self):
        return self.local_wear_depth_m.max(axis=(1, 2))

    @property
    def sensor_indices(self):
        # Fixed physical positions, nearest actual cells, not outcome-selected.
        ic = [(a[:-1] + a[1:]) / 2 for a in self.insert_axes_m]
        hc = [(a[:-1] + a[1:]) / 2 for a in self.holder_axes_m]
        c = self.config
        pos = (
            0.15 * c.thickness_m,
            c.width_m * (0.5 - 0.5 * math.sqrt(c.contact_fraction)),
            c.height_m * (0.5 - 0.5 * math.sqrt(c.contact_fraction)),
        )
        hp = (c.thickness_m + 0.25 * c.holder_length_m, 0.0, 0.0)
        return tuple(int(np.argmin(abs(a - p))) for a, p in zip(ic, pos, strict=True)), tuple(
            int(np.argmin(abs(a - p))) for a, p in zip(hc, hp, strict=True)
        )

    def diagnostics(self):
        d = np.diff(self.time_s)
        patch = self.patch_area_m2 > 0
        return {
            "native_cells": int(
                self.insert_temperature_k[0].size + self.holder_temperature_k[0].size
            ),
            "insert_cells": int(self.insert_temperature_k[0].size),
            "holder_cells": int(self.holder_temperature_k[0].size),
            "steps": len(d),
            "cycles": self.config.cycles,
            "cutting_time_s": float(d[self.cutting].sum()),
            "mechanical_cutting_energy_j": float(d @ self.step_cut_power_w),
            "tool_heat_input_j": float(d @ self.step_tool_heat_w),
            "heat_removed_j": dict(
                zip(
                    ("front", "insert_sides", "holder"),
                    (d @ self.step_heat_out_w).tolist(),
                    strict=True,
                )
            ),
            "net_seating_contact_energy_j": float(d @ self.step_contact_power_w),
            "peak_surface_temperature_k": float(self.step_surface_k.max()),
            "peak_insert_temperature_k": float(self.insert_temperature_k.max()),
            "peak_holder_temperature_k": float(self.holder_temperature_k.max()),
            "final_max_wear_depth_m": float(self.wear_depth_m[-1]),
            "final_patch_mean_wear_m": float(
                np.sum(self.local_wear_depth_m[-1] * self.patch_area_m2) / self.patch_area_m2.sum()
            ),
            "threshold_observed_patch_cells": int((self.threshold_observed & patch).sum()),
            "right_censored_patch_cells": int((~self.threshold_observed & patch).sum()),
            "first_threshold_time_s": float(
                self.threshold_observation_time_s[self.threshold_observed].min()
            )
            if self.threshold_observed.any()
            else None,
            "max_relative_energy_closure": float(np.abs(self.relative_energy_residual).max()),
            "limitations": __doc__,
            "validated": False,
        }


def solve_tool_holder(config=None):
    c = ToolHolderConfig() if config is None else config
    if not isinstance(c, ToolHolderConfig):
        raise TypeError("config must be ToolHolderConfig")
    ia, ha, iy, iz = tool_axes(c)
    patch = patch_area(c, ia)
    A = float(patch.sum())
    if not np.isclose(A, c.contact_area_m2, rtol=1e-10):
        raise RuntimeError("heat patch area mismatch")
    networks = {x: network(c, ia, ha, iy, iz, x) for x in (False, True)}
    cap, _, _, _, _, _, _, insert_ids, holder_ids, js = networks[True]
    T = np.full(len(cap), c.ambient_k)
    wear = np.zeros(patch.shape)
    time = [0.0]
    ih = [T[insert_ids].copy()]
    hh = [T[holder_ids].copy()]
    wh = [wear.copy()]
    cutting = []
    cycles = []
    forcehist = []
    powerhist = []
    heats = []
    surfaces = []
    rates = []
    losses = []
    contact = []
    E = [float(cap @ T)]
    res = [0.0]
    cin = cout = 0.0
    observed = np.zeros_like(wear, dtype=bool)
    event = np.full(wear.shape, c.duration_s, dtype=float)
    cache = {}
    for start, end, active, cycle in cut_intervals(c):
        count = math.ceil((end - start) / c.step_s)
        dt = (end - start) / count
        cap, K, ambient, groups, gh, hface, G, insert_ids, holder_ids, js = networks[active]
        key = (active, round(dt, 12))
        if key not in cache:
            cache[key] = factorized(K + diags(cap / dt))
        solver = cache[key]
        for j in range(count):
            mean = float((wear * patch).sum() / A)
            load = 1 + c.load_modulation * np.cos(2 * np.pi * cycle / c.cycles)
            force = (
                c.cutting_force_n * load * (1 + c.wear_force_gain * mean / c.wear_force_scale_m)
                if active
                else 0.0
            )
            power = force * c.sliding_speed_m_s
            heat = power * c.tool_heat_fraction
            q = heat * patch / A
            rhs = cap / dt * T + ambient * c.ambient_k
            rhs[insert_ids[0]] += q * gh / (gh + hface)
            T_new = solver(rhs)
            surf = (gh * T_new[insert_ids[0]] + hface * c.ambient_k + q) / (gh + hface)
            qout = groups @ (T_new - c.ambient_k)
            qout[0] = float((hface * (surf - c.ambient_k)).sum())
            v = np.where(
                (patch > 0) & active,
                c.wear_coefficient_ref
                * np.exp(c.activation_j_mol / R * (1 / c.wear_reference_temperature_k - 1 / surf))
                * c.normal_force_ratio
                * force
                * c.sliding_speed_m_s
                / (c.hardness_pa * A),
                0.0,
            )
            w_new = wear + dt * v
            if (
                not np.isfinite(T_new).all()
                or not np.isfinite(w_new).all()
                or surf.max() > 1500
                or T_new.min() < c.ambient_k - 1e-7
            ):
                raise RuntimeError("temperature/wear state outside research scope")
            if w_new.max() > 0.08 * c.thickness_m:
                raise RuntimeError("fixed insert geometry no longer applicable")
            hit = (~observed) & (wear < c.wear_threshold_m) & (w_new >= c.wear_threshold_m)
            event[hit] = time[-1] + (c.wear_threshold_m - wear[hit]) / v[hit]
            observed |= hit
            T, wear = T_new, w_new
            time.append(start + (j + 1) * dt)
            ih.append(T[insert_ids].copy())
            hh.append(T[holder_ids].copy())
            wh.append(wear.copy())
            cutting.append(active)
            cycles.append(cycle)
            forcehist.append(force)
            powerhist.append(power)
            heats.append(heat)
            surfaces.append(surf.copy())
            rates.append(v.copy())
            losses.append(qout.copy())
            contact.append(float((G * (T[insert_ids[-1]] - T[js])).sum()))
            cin += dt * heat
            cout += dt * qout.sum()
            E.append(float(cap @ T))
            res.append((E[-1] - E[0] - cin + cout) / max(1.0, abs(E[0]) + abs(cin) + abs(cout)))
    if max(abs(np.asarray(res))) > 1e-8:
        raise RuntimeError("native thermal closure failed")
    return ToolHolderResult(
        c,
        ia,
        ha,
        *map(
            np.asarray,
            (
                time,
                ih,
                hh,
                wh,
                cutting,
                cycles,
                forcehist,
                powerhist,
                heats,
                surfaces,
                rates,
                losses,
                contact,
                E,
                res,
            ),
        ),
        observed,
        event,
        patch,
    )


def tool_observations(r, seed=2027, every_steps=4, missing_probability=0.08):
    if (
        type(seed) is not int
        or seed < 0
        or type(every_steps) is not int
        or every_steps < 1
        or not 0 <= missing_probability < 1
    ):
        raise ValueError("invalid observation options")
    idx = np.arange(1, len(r.time_s), every_steps)
    i, j = r.sensor_indices
    actual = np.column_stack(
        (
            r.insert_temperature_k[(idx, *i)],
            r.holder_temperature_k[(idx, *j)],
            r.step_force_n[idx - 1],
            r.step_cut_power_w[idx - 1],
        )
    )
    rng = np.random.default_rng(seed)
    noisy = actual + rng.normal(0.0, [1.5, 1.0, 4.0, 7.0], actual.shape)
    valid = rng.random(actual.shape) >= missing_probability
    return {
        "time_s": r.time_s[idx],
        "channels": np.array(CHANNELS),
        "values": np.where(valid, noisy, 0.0),
        "observed": valid,
        "cutting": r.cutting[idx - 1],
        "cycle_index": r.cycle_index[idx - 1],
    }
