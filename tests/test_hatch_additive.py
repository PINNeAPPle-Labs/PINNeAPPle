"""Hatch activation geometry and actual conservative native replay."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from examples.industrial_lpm.hatch_additive import archive_native, audit_config
from pinneapple_simulation.metallurgy.hatch_additive import (
    HatchConfig,
    event_plan,
    initial_active,
    rate,
    solve_hatch,
)


def test_graded_geometry_and_physical_events():
    c = HatchConfig()
    assert np.isclose(
        c.volume.sum(),
        c.length_m * c.width_m * (c.substrate_height_m + c.layers * c.layer_height_m),
    )
    assert np.all(np.diff(np.diff(c.axes[2])[: c.substrate_cells]) < 0)
    events = [x for x in event_plan(c) if x[0] >= 0]
    assert len(events) == c.layers * c.tracks * c.segments
    assert len({tuple(x[:3]) for x in events}) == len(events)
    assert events[0][4] < events[0][5] and events[c.segments][4] > events[c.segments][5]
    assert np.isclose(
        sum(x[3] for x in events), c.layers * c.tracks * c.length_m / c.scan_speed_m_s
    )


def test_independent_uniform_and_gaussian_limits():
    c = HatchConfig()
    a = initial_active(c)
    T = np.where(a, c.ambient_k, np.nan)
    rhs, p, loss, area, base = rate(c, T, a, [np.nan, np.nan])
    assert np.array_equal(rhs, np.zeros(c.shape)) and p == loss == 0
    assert np.isclose(
        area, c.length_m * c.width_m + 2 * c.substrate_height_m * (c.length_m + c.width_m)
    )
    assert np.isclose(base, c.length_m * c.width_m)
    xy = np.array([c.length_m / 2, 0.0])
    rhs, p, loss, _, _ = rate(c, T, a, xy)
    x, y, _ = c.axes
    sigma = c.spot_radius_m / 2
    exact = (
        c.absorptivity
        * c.laser_power_w
        * np.diff(ndtr((np.array([x[0], x[-1]]) - xy[0]) / sigma))[0]
        * np.diff(ndtr((np.array([y[0], y[-1]]) - xy[1]) / sigma))[0]
    )
    assert np.isclose(p, exact, rtol=1e-12) and np.isclose(rhs.sum(), p)
    assert not np.any(rhs[~a])


def test_enthalpy_inverse_and_actual_hatch_tamper(tmp_path):
    c = HatchConfig()
    T = np.array(
        [
            c.ambient_k,
            c.solidus_k - 1,
            c.solidus_k,
            c.solidus_k + 50,
            c.liquidus_k,
            c.liquidus_k + 100,
        ]
    )
    assert np.allclose(c.temperature(c.enthalpy(T)), T)
    r = solve_hatch(c)
    d = r.diagnostics(c)
    assert d["peak_liquid_fraction"] > 0 and d["peak_latent_j"] > 0
    assert d["energy_residual"] < 1e-10 and d["mass_residual"] < 1e-10
    assert np.isclose(
        d["deposited_mass_kg"],
        c.density_kg_m3 * c.length_m * c.width_m * c.layer_height_m * c.layers,
    )
    active = np.isfinite(r.temperature_k)
    assert (
        active[1].sum() - active[0].sum() == c.cells_per_segment * c.cells_per_track * c.layer_cells
    )
    assert active[-1].all() and np.all(active[1:] >= active[:-1])
    _, q, y = archive_native(c, r, tmp_path)
    audit = audit_config(tmp_path / "native_fields.npz", c, q, y)
    assert max(audit) < 1e-9
    assert all(type(v) is float for v in audit)
    # Stored LPM queries and labels are float32; the independently reconstructed
    # native coordinates remain float64.
    assert (
        max(
            audit_config(
                tmp_path / "native_fields.npz", c, q.astype(np.float32), y.astype(np.float32)
            )
        )
        < 1e-9
    )
    wrong = y.copy()
    wrong[-1, 1] += 50
    with pytest.raises(ValueError, match="target reconstruction"):
        audit_config(tmp_path / "native_fields.npz", c, q, wrong)
    with np.load(tmp_path / "native_fields.npz", allow_pickle=False) as a:
        data = {k: a[k].copy() for k in a.files}
    data["exposed_area_m2"][2] *= 1.1
    np.savez_compressed(tmp_path / "tamper.npz", **data)
    with pytest.raises(ValueError, match="ledger mismatch"):
        audit_config(tmp_path / "tamper.npz", c, q, y)


def test_mesh_invariant_physical_mass_and_exposure():
    c = HatchConfig()
    small = replace(c, cells_per_segment=2, cells_per_track=2, layer_cells=1, substrate_cells=3)
    a = solve_hatch(c).diagnostics(c)
    b = solve_hatch(small).diagnostics(small)
    assert np.isclose(a["deposited_mass_kg"], b["deposited_mass_kg"])
    assert np.isclose(a["exposed_area_time_m2s"], b["exposed_area_time_m2s"], rtol=1e-10)
