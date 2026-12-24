"""Actual layer-activation coupon LPM and independent native ledger."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from pinneapple_simulation.metallurgy.layerwise_additive import (
    LIMITATIONS,
    AdditiveConfig,
    solve_layerwise_additive,
    stable_step,
)

from .continuous_casting import brick_mesh

CASE_NAME = "metal_layerwise_additive"
FIELDS = {
    "temperature_k": "K",
    "peak_temperature_k": "K",
    "liquid_fraction": "1",
    "peak_liquid_fraction": "1",
    "liquid_time_s": "s",
}


def config_for(g, o):
    geom = dict(g)
    # Explicit selector emulates two discrete geometry families in continuous sampler.
    code = geom.pop("layer_count_code")
    if not 2 <= code < 4:
        raise ValueError("layer_count_code must lie in [2,4)")
    return AdditiveConfig(**geom, **o, layers=int(code))


def target_for(c, T, time):
    liquid = c.liquid(T)
    melt_time = np.sum(
        np.diff(time)[:, None, None, None]
        * np.where(np.isfinite(liquid[1:]), liquid[1:] > 0, False),
        axis=0,
    )
    return np.column_stack(
        (
            T[-1].ravel(),
            np.nanmax(T, axis=0).ravel(),
            liquid[-1].ravel(),
            np.nanmax(liquid, axis=0).ravel(),
            melt_time.ravel(),
        )
    )


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    s = solve_layerwise_additive(c)
    mesh = brick_mesh(c.axes)
    mesh.export(folder)
    q = mesh.nodes[mesh.cells].mean(1)
    y = target_for(c, s.temperature_k, s.time_s)
    np.savez_compressed(folder / "native_fields.npz", **asdict(s), query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle 3-D explicit active-layer enthalpy FV",
                "configuration": asdict(c),
                "diagnostics": s.diagnostics(c),
                "scope": LIMITATIONS,
                "query": "actual occupied FV cell centres at final time, all layers active; past inactive cells NaN",
                "layer_activation": "Complete prelaid layer activated at feed T before each scan; no consolidation or powder spreading",
                "liquid_time_semantics": "Right-endpoint time quadrature of nonzero liquid fraction; not melt-pool residence measurement",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, q, y


def audit_native(path, g, o, q, target):
    """Independently reconstruct actual source, activation, thermal loss and energy ledger."""
    c = config_for(g, o)
    shape = c.shape
    mesh = brick_mesh(c.axes)
    expected_q = mesh.nodes[mesh.cells].mean(1)
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        T = a["temperature_k"]
        H = a["enthalpy_j_m3"]
        counts = a["active_count"]
        xy = a["laser_xy_m"]
        power = a["absorbed_power_w"]
        loss = a["boundary_loss_w"]
        activation = a["activation_energy_j"]
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
            or T.shape != (len(t), *shape)
            or H.shape != T.shape
            or counts.shape != t.shape
            or xy.shape != (len(t), 2)
            or not all(
                v.shape == t.shape and np.isfinite(v).all() for v in (power, loss, activation)
            )
            or counts[0] != c.substrate_layers
            or counts[-1] != shape[2]
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any((np.diff(counts) < 0) | (np.diff(counts) > 1))
            or not np.isfinite(H).all()
            or np.any(np.diff(t) > stable_step(c) * (1 + 1e-9))
        ):
            raise ValueError("invalid native activation/time histories")
        active = np.arange(shape[2])[None, None, None, :] < counts[:, None, None, None]
        active = np.broadcast_to(active, T.shape)
        if not np.array_equal(np.isfinite(T), active) or np.any(H[~active] != 0):
            raise ValueError("invalid inactive-cell semantics")
        if (
            np.any(T[active] < c.ambient_k - 1e-8)
            or np.any(T[active] > c.maximum_temperature_k)
            or not np.allclose(T[0][active[0]], c.initial_k)
        ):
            raise ValueError("invalid thermal range")
        cp = c.heat_capacity_j_kgk
        rho = c.density_kg_m3
        f = np.clip(
            (np.where(active, T, 0.0) - c.solidus_k) / (c.liquidus_k - c.solidus_k), 0.0, 1.0
        )
        reconstructed = np.where(
            active, rho * (cp * np.where(active, T, 0.0) + c.latent_heat_j_kg * f), 0.0
        )
        if not np.allclose(H, reconstructed, rtol=1e-10, atol=1e-6):
            raise ValueError("enthalpy-temperature constitutive mismatch")
        expected_t = target_for(c, T, t)
        if not np.allclose(q, expected_q, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, expected_t, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native additive target reconstruction mismatch")
        # Independent event reconstruction using declared stage lengths and equal
        # timesteps; Gaussian normal CDF rather than the solver's erf expression.
        scan_duration = c.length_m / c.scan_speed_m_s
        expected_dt = []
        expected_xy = []
        expected_counts = []
        for layer in range(c.layers):
            n = int(np.ceil(scan_duration / stable_step(c)))
            expected_dt.extend([scan_duration / n] * n)
            expected_xy.extend(
                [
                    (c.length_m * ((i + 0.5) / n if layer % 2 == 0 else 1 - (i + 0.5) / n), 0.0)
                    for i in range(n)
                ]
            )
            expected_counts.extend([c.substrate_layers + layer + 1] * n)
            nd = int(np.ceil(c.interlayer_dwell_s / stable_step(c)))
            expected_dt.extend([c.interlayer_dwell_s / nd] * nd)
            expected_xy.extend([(np.nan, np.nan)] * nd)
            expected_counts.extend([c.substrate_layers + layer + 1] * nd)
        nf = int(np.ceil(c.final_cool_s / stable_step(c)))
        expected_dt.extend([c.final_cool_s / nf] * nf)
        expected_xy.extend([(np.nan, np.nan)] * nf)
        expected_counts.extend([shape[2]] * nf)
        if (
            not np.allclose(np.diff(t), expected_dt, rtol=1e-9, atol=1e-12)
            or not np.allclose(xy[1:], expected_xy, rtol=1e-10, atol=1e-12, equal_nan=True)
            or not np.array_equal(counts[1:], expected_counts)
        ):
            raise ValueError("native path or layer timing mismatch")
        x, y, _ = c.axes
        dx = c.spacing
        V = c.volume
        powers = [0.0]
        losses = [0.0]
        adds = [0.0]
        residual_max = 0.0
        for i, dt in enumerate(np.diff(t), 1):
            n = counts[i]
            prev = counts[i - 1]
            temp = T[i - 1, :, :, :n].copy()
            if n > prev:
                temp[:, :, prev:] = c.feed_k
            add = (n - prev) * c.nx * c.ny * V * rho * cp * c.feed_k
            adds.append(add)
            # New top/external faces are evaluated at the previous explicit
            # state including activated fresh powder.
            out = c.exposed_film_w_m2k * (
                V / dx[0] * ((temp[0] - c.ambient_k).sum() + (temp[-1] - c.ambient_k).sum())
                + V / dx[1] * ((temp[:, 0] - c.ambient_k).sum() + (temp[:, -1] - c.ambient_k).sum())
                + V / dx[2] * (temp[:, :, -1] - c.ambient_k).sum()
            )
            out += c.base_film_w_m2k * V / dx[2] * (temp[:, :, 0] - c.ambient_k).sum()
            losses.append(float(out))
            pwr = 0.0
            if np.isfinite(xy[i]).all():
                std = c.spot_radius_m / 2
                gx = ndtr((x[-1] - xy[i, 0]) / std) - ndtr((x[0] - xy[i, 0]) / std)
                gy = ndtr((y[-1] - xy[i, 1]) / std) - ndtr((y[0] - xy[i, 1]) / std)
                pwr = c.absorptivity * c.laser_power_w * gx * gy
            powers.append(float(pwr))
            residual = V * (H[i].sum() - H[i - 1].sum()) - add - dt * (pwr - out)
            residual_max = max(
                residual_max, abs(residual) / max(abs(add) + abs(dt * (pwr - out)), 1.0)
            )
        if not all(
            np.allclose(v, w, rtol=1e-9, atol=1e-9)
            for v, w in ((power, powers), (loss, losses), (activation, adds))
        ):
            raise ValueError("native source, loss or activation ledger mismatch")
        las = np.r_[0.0, np.cumsum(np.diff(t) * np.asarray(powers[1:]))]
        cool = np.r_[0.0, np.cumsum(np.diff(t) * np.asarray(losses[1:]))]
        added = np.cumsum(adds)
        inventory = V * H.reshape(len(t), -1).sum(1)
        balance = inventory - inventory[0] - added - las + cool
        closure = float(np.max(abs(balance) / np.maximum(1.0, inventory[0] + added + las)))
        for key, computed in (
            ("cumulative_absorbed_j", las), ("cumulative_loss_j", cool),
            ("cumulative_activation_j", added), ("inventory_j", inventory),
        ):
            if not np.allclose(a[key], computed, rtol=1e-9, atol=1e-9):
                raise ValueError("native cumulative energy ledger mismatch")
        return closure, float(residual_max)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Activated layerwise additive coupon",
        domain="civil metal manufacturing",
        fields=FIELDS,
        field_scale=(1000.0, 1500.0, 1.0, 1.0, 0.1),
        characteristic_length_m=0.01,
        geometry_params={
            "length_m": (0.009, 0.012),
            "width_m": (0.003, 0.004),
            "layer_height_m": (0.00035, 0.00045),
            "layer_count_code": (2.0, 3.99),
        },
        operating_params={
            "laser_power_w": (330.0, 450.0),
            "absorptivity": (0.35, 0.45),
            "spot_radius_m": (0.00055, 0.00075),
            "scan_speed_m_s": (0.05, 0.07),
            "feed_k": (450.0, 650.0),
            "interlayer_dwell_s": (0.025, 0.055),
        },
        tolerance=0.20,
        reference={
            "name": "PINNeAPPle active-layer actual enthalpy FV",
            "implements": "solver",
            "provenance": LIMITATIONS,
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
