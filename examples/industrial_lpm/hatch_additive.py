"""LPM binding and independent replay of actual graded hatch FV histories."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from pinneapple_simulation.metallurgy.hatch_additive import (
    SCOPE,
    HatchConfig,
    solve_hatch,
    stable_step,
)

from .continuous_casting import brick_mesh

CASE_NAME = "metal_hatch_additive"
FIELDS = {
    "temperature_k": "K",
    "peak_temperature_k": "K",
    "peak_liquid_fraction": "1",
    "liquid_time_s": "s",
    "activation_time_s": "s",
    "post_liquid_cooling_rate_k_s": "K/s",
}


def config_for(g, o):
    g = dict(g)
    layers = int(g.pop("layer_count_code"))
    tracks = int(g.pop("track_count_code"))
    return HatchConfig(**g, **o, layers=layers, tracks=tracks)


def target_for(c, T, time):
    active = np.isfinite(T)
    liquid = np.where(active, c.liquid(T), 0.0)
    first = np.argmax(active, axis=0)
    activation = time[np.maximum(first - 1, 0)]
    elapsed = np.sum(np.diff(time)[:, None, None, None] * (liquid[1:] > 0), axis=0)
    # Cooling rate only on intervals AFTER prior liquid phase; not microstructure.
    prior = np.maximum.accumulate(liquid, axis=0)[:-1] > 0
    cooling = np.zeros_like(T[1:])
    np.divide(
        T[:-1] - T[1:],
        np.diff(time)[:, None, None, None],
        out=cooling,
        where=prior & active[:-1] & active[1:],
    )
    cooling = np.maximum(cooling, 0.0).max(0)
    return np.column_stack(
        [
            T[-1].ravel(),
            np.nanmax(T, axis=0).ravel(),
            liquid.max(0).ravel(),
            elapsed.ravel(),
            activation.ravel(),
            cooling.ravel(),
        ]
    )


def archive_native(c, r, folder):
    mesh = brick_mesh(c.axes)
    mesh.export(folder)
    q = mesh.nodes[mesh.cells].mean(1)
    y = target_for(c, r.temperature_k, r.time_s)
    np.savez_compressed(folder / "native_fields.npz", **asdict(r), query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle actual 3-D graded enthalpy FV",
                "configuration": asdict(c),
                "diagnostics": r.diagnostics(c),
                "scope": SCOPE,
                "activation": "Physical hatch segments with fixed area; cells activated at start of each segment; temperature absent before activation; final field includes all substrate and deposited cells.",
                "query": "Actual final occupied FV cell centres. Activation time labels event-start of first archived active interval; cooling rate is maximum positive time-difference after previous nonzero equilibrium liquid fraction, not a solidification microstructure model.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, q, y


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    return archive_native(c, solve_hatch(c), folder)


def _schedule(c):
    """Rebuild physical track order and per-step activity independently."""
    events = []
    elapsed = 0.0
    e = -1
    cps = c.cells_per_segment
    cpt = c.cells_per_track
    act = np.zeros(c.shape, bool)
    act[:, :, : c.substrate_cells] = True

    def emit(duration, block=None, coords=None):
        nonlocal elapsed, e
        e += 1
        n = int(np.ceil(duration / stable_step(c)))
        dt = duration / n
        for j in range(n):
            add = np.zeros(c.shape, bool)
            if block is not None and j == 0:
                layer, row, seg = block
                for x in range(seg * cps, (seg + 1) * cps):
                    for y in range(row * cpt, (row + 1) * cpt):
                        add[
                            x,
                            y,
                            c.substrate_cells + layer * c.layer_cells : c.substrate_cells
                            + (layer + 1) * c.layer_cells,
                        ] = True
                if np.any(act & add):
                    raise ValueError("duplicate scheduled block")
                act[add] = True
            if coords is None:
                xy = np.array([np.nan, np.nan])
            else:
                xa, xb, y = coords
                xy = np.array([xa + (xb - xa) * (j + 0.5) / n, y])
            elapsed += dt
            events.append((e, dt, elapsed, act.copy(), add, xy))

    for layer in range(c.layers):
        rows = range(c.tracks) if layer % 2 == 0 else reversed(range(c.tracks))
        for track, row in enumerate(rows):
            forward = (layer * c.tracks + track) % 2 == 0
            for seg in range(c.segments) if forward else reversed(range(c.segments)):
                xa = c.length_m * seg / c.segments
                xb = c.length_m * (seg + 1) / c.segments
                if not forward:
                    xa, xb = xb, xa
                emit(
                    c.length_m / (c.segments * c.scan_speed_m_s),
                    (layer, row, seg),
                    (xa, xb, c.width_m * ((row + 0.5) / c.tracks - 0.5)),
                )
            if track + 1 < c.tracks:
                emit(c.turn_dwell_s)
        emit(c.layer_dwell_s)
    emit(c.final_cool_s)
    return events


def audit_config(path, c, q, target):
    """Replay energy updates from independent directional face traversal and normal-CDF source."""
    V = c.volume
    mesh = brick_mesh(c.axes)
    nx, ny, nz = c.shape
    dims = [np.diff(v) for v in c.axes]
    widths = [
        np.broadcast_to(v.reshape(tuple(len(v) if i == j else 1 for i in range(3))), c.shape)
        for j, v in enumerate(dims)
    ]
    k = np.broadcast_to(
        np.where(np.arange(nz) < c.substrate_cells, c.substrate_k_w_mk, c.deposit_k_w_mk)[
            None, None, :
        ],
        c.shape,
    )
    schedule = _schedule(c)
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        T = a["temperature_k"]
        H = a["enthalpy_j_m3"]
        event = a["event_id"]
        xy = a["laser_xy_m"]
        powers = a["absorbed_w"]
        losses = a["loss_w"]
        adds = a["activation_j"]
        mass = a["deposited_kg"]
        areas = a["exposed_area_m2"]
        bases = a["base_area_m2"]
        if (
            t.shape != (len(schedule) + 1,)
            or t[0] != 0
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
            or T.shape != (len(t), *c.shape)
            or H.shape != T.shape
            or not np.isfinite(H).all()
            or xy.shape != (len(t), 2)
            or event.shape != t.shape
            or event[0] != -1
            or not all(
                v.shape == t.shape and np.isfinite(v).all()
                for v in (powers, losses, adds, mass, areas, bases)
            )
            or any(v[0] != 0 for v in (powers, losses, adds, mass))
            or np.isfinite(xy[0]).any()
        ):
            raise ValueError("invalid native hatch archive")
        before = np.zeros(c.shape, bool)
        before[:, :, : c.substrate_cells] = True
        if not np.array_equal(np.isfinite(T[0]), before) or not np.allclose(
            T[0][before], c.initial_k
        ):
            raise ValueError("invalid initial activation")
        expected_area = c.length_m * c.width_m + 2 * c.substrate_height_m * (c.length_m + c.width_m)
        if not np.isclose(areas[0], expected_area, rtol=1e-10) or not np.isclose(
            bases[0], c.length_m * c.width_m, rtol=1e-10
        ):
            raise ValueError("invalid initial exposed area")
        real = np.isfinite(T)
        safe = np.where(real, T, c.ambient_k)
        f = np.clip((safe - c.solidus_k) / (c.liquidus_k - c.solidus_k), 0.0, 1.0)
        recomputed = np.where(
            real, c.density_kg_m3 * (c.cp_j_kgk * (safe - c.ambient_k) + c.latent_j_kg * f), 0.0
        )
        if (
            not np.allclose(H, recomputed, rtol=1e-10, atol=1e-5)
            or safe.min() < c.ambient_k - 1e-8
            or safe.max() > c.max_temperature_k
        ):
            raise ValueError("native constitutive/thermal envelope mismatch")
        if not np.allclose(
            q, mesh.nodes[mesh.cells].mean(1), atol=1e-8, rtol=1e-6
        ) or not np.allclose(target, target_for(c, T, t), atol=1e-7, rtol=1e-6):
            raise ValueError("native hatch target reconstruction mismatch")
        cumulative = 0.0
        global_err = 0.0
        local_err = 0.0
        mass_err = 0.0
        area_err = 0.0
        initial_inventory = float((H[0] * V).sum())
        initial_mass = c.density_kg_m3 * V[before].sum()
        deposited = 0.0
        energy_scale = max(initial_inventory, 1.0)
        for i, (evt, dt, end, act, add, pos) in enumerate(schedule, 1):
            if (
                event[i] != evt
                or not np.isclose(t[i], end, rtol=1e-10, atol=1e-12)
                or not np.allclose(xy[i], pos, equal_nan=True, atol=1e-12, rtol=1e-9)
                or not np.array_equal(real[i], act)
            ):
                raise ValueError("native hatch event/activation mismatch")
            old = np.where(add, c.feed_k, safe[i - 1])
            old_h = H[i - 1].copy()
            new_h = c.density_kg_m3 * c.cp_j_kgk * (c.feed_k - c.ambient_k)
            old_h[add] = new_h
            add_energy = float(new_h * V[add].sum())
            add_mass = float(c.density_kg_m3 * V[add].sum())
            deposited += add_mass
            rhs = np.zeros(c.shape)
            loss = 0.0
            area = 0.0
            base = 0.0
            # Six direction traversal. Padding is inactive; each internal
            # conduction face is computed on each side without using solver rate().
            for axis in range(3):
                local_area = V / widths[axis]
                for direction in (-1, 1):
                    neigh = np.roll(act, -direction, axis=axis)
                    nt = np.roll(old, -direction, axis=axis)
                    nk = np.roll(k, -direction, axis=axis)
                    nw = np.roll(widths[axis], -direction, axis=axis)
                    boundary = [slice(None)] * 3
                    boundary[axis] = 0 if direction == -1 else -1
                    boundary = tuple(boundary)
                    neigh[boundary] = False
                    conduct = local_area / (widths[axis] / (2 * k) + nw / (2 * nk))
                    rhs += np.where(act & neigh, conduct * (nt - old), 0.0)
                    exposed = act & ~neigh
                    base_mask = np.zeros(c.shape, bool)
                    if axis == 2 and direction == -1:
                        base_mask[boundary] = exposed[boundary]
                    surf = np.where(exposed, local_area, 0.0)
                    base += float(surf[base_mask].sum())
                    area += float(surf[~base_mask].sum())
                    out = (
                        surf
                        * np.where(base_mask, c.base_film_w_m2k, c.film_w_m2k)
                        * (old - c.ambient_k)
                    )
                    rhs -= out
                    loss += float(out.sum())
            pwr = 0.0
            if np.isfinite(pos).all():
                x, y, _ = c.axes
                sigma = c.spot_radius_m / 2
                flux = (
                    c.absorptivity
                    * c.laser_power_w
                    * np.outer(
                        np.diff(ndtr((x - pos[0]) / sigma)), np.diff(ndtr((y - pos[1]) / sigma))
                    )
                )
                top = act.sum(2) - 1
                ii, jj = np.indices((nx, ny))
                rhs[ii, jj, top] += flux
                pwr = float(flux.sum())
            expect_h = old_h + dt * rhs / V
            local_err = max(
                local_err,
                float(np.max(abs((H[i] - expect_h) * V)))
                / max(1.0, abs(add_energy) + abs(dt * pwr) + abs(dt * loss)),
            )
            cumulative += add_energy + dt * (pwr - loss)
            energy_scale += add_energy + dt * pwr
            inventory = float((H[i] * V).sum())
            global_err = max(
                global_err, abs(inventory - initial_inventory - cumulative) / max(energy_scale, 1.0)
            )
            mass_err = max(
                mass_err,
                abs(float(c.density_kg_m3 * V[act].sum()) - initial_mass - deposited)
                / max(initial_mass + deposited, 1e-15),
            )
            area_err = max(
                area_err,
                abs(area - areas[i]) / max(area, 1e-15),
                abs(base - bases[i]) / max(base, 1e-15),
            )
            if not np.allclose(
                [powers[i], losses[i], adds[i], mass[i], areas[i], bases[i]],
                [pwr, loss, add_energy, add_mass, area, base],
                rtol=1e-9,
                atol=1e-12,
            ):
                raise ValueError("native hatch face/source/activation ledger mismatch")
        if not real[-1].all() or max(global_err, local_err, mass_err, area_err) > 1e-9:
            raise ValueError("native hatch independent conservation replay failed")
        return tuple(float(v) for v in (global_err, local_err, mass_err, area_err))


def audit_native(path, g, o, q, target):
    return audit_config(path, config_for(g, o), q, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Hatch-segment activated additive coupon",
        domain="civil metal manufacturing",
        fields=FIELDS,
        field_scale=(1000.0, 1800.0, 1.0, 0.1, 0.5, 1e5),
        characteristic_length_m=0.008,
        geometry_params={
            "length_m": (0.0075, 0.0085),
            "width_m": (0.003, 0.0035),
            "layer_height_m": (0.00038, 0.00044),
            "substrate_height_m": (0.00115, 0.00135),
            "layer_count_code": (2.0, 3.99),
            "track_count_code": (2.0, 3.99),
        },
        operating_params={
            "laser_power_w": (385.0, 460.0),
            "absorptivity": (0.35, 0.42),
            "spot_radius_m": (0.0006, 0.00074),
            "scan_speed_m_s": (0.075, 0.095),
            "feed_k": (480.0, 620.0),
            "layer_dwell_s": (0.025, 0.045),
        },
        tolerance=0.2,
        reference={
            "name": "Native graded conservative hatch enthalpy FV",
            "implements": "solver",
            "provenance": SCOPE,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=m.points, normals=m.normals, query=q, target=t)

    return p, simulate
