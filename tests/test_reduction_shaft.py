"""Independent balances and discretisation tests for the axial research solver."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.metallurgy import ShaftConfig, solve_reduction_shaft


def small(**kwargs):
    return replace(ShaftConfig(cells=12, duration_s=20.0, snapshots=5), **kwargs)


def test_public_api():
    import pinneapple as pp

    assert pp.metallurgy.ShaftConfig is ShaftConfig
    assert pp.metallurgy.solve_reduction_shaft is solve_reduction_shaft


@pytest.mark.parametrize(
    "kwargs",
    [
        {"feed_h2": 0.99},
        {"cells": 1},
        {"gas_inlet_k": 2100},
        {"rate_co_s": -1},
        {"radius_m": 0},
        {"duration_s": float("nan")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        small(**kwargs)


def test_uniform_state_no_reaction_no_heat_exchange():
    c = small(
        rate_h2_s=0.0,
        rate_co_s=0.0,
        heat_exchange_w_m3_k=0.0,
        gas_inlet_k=800.0,
        solid_inlet_k=800.0,
    )
    r = solve_reduction_shaft(c)
    np.testing.assert_allclose(
        r.state, np.broadcast_to(r.state[0], r.state.shape), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(r.cumulative_inlet, r.cumulative_outlet, rtol=1e-12, atol=1e-7)
    assert np.all(r.cumulative_reaction_mol == 0)


def test_single_upwind_step_inlet_boundary_and_direction():
    # One step, no sources. Gas energy donor is bottom inlet, not solid inlet
    # or the top. After the step only first cell has a changed gas temperature.
    c = small(
        duration_s=0.1,
        snapshots=2,
        max_step_s=0.1,
        rate_h2_s=0.0,
        rate_co_s=0.0,
        heat_exchange_w_m3_k=0.0,
    )
    r = solve_reduction_shaft(c)
    assert r.steps == 1
    expected = np.full(c.cells, c.solid_inlet_k)
    expected[0] += (0.1 * c.gas_speed_m_s / (c.length_m / c.cells)) * (
        c.gas_inlet_k - c.solid_inlet_k
    )
    np.testing.assert_allclose(r.gas_temperature_k[-1], expected, rtol=0, atol=1e-12)
    assert np.allclose(r.solid_temperature_k[-1], c.solid_inlet_k)
    np.testing.assert_allclose(
        r.cumulative_inlet[-1, 7], 0.1 * c.gas_bulk_flow_m3_s * c.gas_capacity * c.gas_inlet_k
    )
    np.testing.assert_allclose(
        r.cumulative_outlet[-1, 7], 0.1 * c.gas_bulk_flow_m3_s * c.gas_capacity * c.solid_inlet_k
    )


@pytest.mark.parametrize("h2,co", [(True, False), (False, True), (True, True)])
def test_independent_element_and_enthalpy_closure(h2, co):
    c = small(rate_h2_s=0.2 if h2 else 0.0, rate_co_s=0.12 if co else 0.0)
    r = solve_reduction_shaft(c)
    v = np.pi * c.radius_m**2 * c.length_m / c.cells

    # Compute elemental bookkeeping independently from solver's invariant_matrix.
    def invariants(x):
        H2, H2O, CO, CO2, N2, Fe, oxygen_atoms, Eg, Es = np.moveaxis(x, -1, 0)
        return np.stack(
            [
                Fe,
                H2O + CO + 2 * CO2 + oxygen_atoms,
                2 * (H2 + H2O),
                CO + CO2,
                2 * N2,
                Eg + Es + c.enthalpy_h2_j_mol_o * H2O + c.enthalpy_co_j_mol_o * CO2,
            ],
            axis=-1,
        )

    storage = invariants(r.state.sum(axis=1) * v)
    net_in = invariants(r.cumulative_inlet) - invariants(r.cumulative_outlet)
    np.testing.assert_allclose(storage - storage[0], net_in, atol=1e-4, rtol=5e-8)
    change = v * (r.state[-1].sum(axis=0) - r.state[0].sum(axis=0))
    net = r.cumulative_inlet[-1] - r.cumulative_outlet[-1]
    rh, rc = r.cumulative_reaction_mol[-1]
    # Each gas reaction separately closes with actually accumulated boundary flux.
    np.testing.assert_allclose(
        (change - net)[:7], [-rh, rh, -rc, rc, 0.0, 0.0, -(rh + rc)], atol=1e-6, rtol=1e-8
    )
    assert (rh > 0) == h2
    assert (rc > 0) == co
    assert r.oxygen_removal_fraction[-1, 0] > 0
    assert r.oxygen_removal_fraction.min() >= -1e-12
    assert r.oxygen_removal_fraction.max() <= 1.0
    assert r.gas_mole_fraction.min() >= 0.0
    np.testing.assert_allclose(r.gas_mole_fraction.sum(axis=-1), 1.0, atol=1e-14)
    np.testing.assert_allclose(r.state[..., :5].sum(axis=-1), c.gas_inventory_mol_m3, atol=1e-12)
    assert np.max(np.abs(r.relative_residual)) < 1e-10


def test_exact_local_heat_exchange_after_uniform_donor_step():
    c = small(duration_s=0.01, snapshots=2, max_step_s=0.01, rate_h2_s=0.0, rate_co_s=0.0)
    r = solve_reduction_shaft(c)
    cg, cs = c.gas_capacity, c.solid_capacity_j_m3_k
    tg = c.solid_inlet_k + 0.01 * c.gas_speed_m_s / (c.length_m / c.cells) * (
        c.gas_inlet_k - c.solid_inlet_k
    )
    ts = c.solid_inlet_k
    q = (
        (tg - ts)
        * (1 - np.exp(-c.heat_exchange_w_m3_k * (1 / cg + 1 / cs) * 0.01))
        / (1 / cg + 1 / cs)
    )
    assert r.gas_temperature_k[-1, 0] == pytest.approx(tg - q / cg)
    assert r.solid_temperature_k[-1, 0] == pytest.approx(ts + q / cs)


def test_time_step_refinement_reduces_error():
    c = small(duration_s=20.0, cells=12, snapshots=2, max_step_s=0.1)
    runs = [solve_reduction_shaft(replace(c, max_step_s=dt)) for dt in (0.1, 0.05, 0.0125)]
    errors = [
        np.linalg.norm(r.gas_mole_fraction[-1] - runs[-1].gas_mole_fraction[-1]) for r in runs[:2]
    ]
    assert 0 < errors[1] < errors[0]


def test_axial_refinement_reduces_error():
    c = small(duration_s=20.0, snapshots=2, max_step_s=0.025)
    runs = [solve_reduction_shaft(replace(c, cells=n)) for n in (12, 24, 48)]
    # Conservative restriction fine cell averages onto their coarse parent slabs.
    h2 = runs[-1].gas_mole_fraction[-1, :, 0]
    errors = [
        np.sqrt(
            np.mean(
                (r.gas_mole_fraction[-1, :, 0] - h2.reshape(r.config.cells, -1).mean(axis=1)) ** 2
            )
        )
        for r in runs[:2]
    ]
    assert 0 < errors[1] < errors[0]


def test_native_lpm_provenance(tmp_path):
    from examples.industrial_lpm.reduction_shaft import FIELDS, audit_native_ledger, simulate_native

    g = {"length_m": 6.0, "radius_m": 1.2}
    o = {"duration_s": 5.0, "gas_inlet_k": 1150.0, "solid_inlet_k": 760.0}
    p, n, q, t = simulate_native(g, o, tmp_path / "case")
    assert p.shape == n.shape == (128, 3)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)
    assert q.shape == (48, 3) and t.shape == (48, len(FIELDS))
    with np.load(tmp_path / "case/native_fields.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(d["lpm_target"], t)
        np.testing.assert_array_equal(d["lpm_query_m"], q)
        np.testing.assert_allclose(q[:, 2], 0.5 * (d["z_edges_m"][1:] + d["z_edges_m"][:-1]))
    meta = json.loads((tmp_path / "case/provenance.json").read_text())
    assert "cross-sectional averages" in meta["query_semantics"]
    assert meta["diagnostics"]["validated"] is False
    assert (tmp_path / "case/surface.obj").exists()

    archive = tmp_path / "case/native_fields.npz"
    assert audit_native_ledger(archive, g, o, q, t) < 1e-10
    with np.load(archive, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["cumulative_outlet"][-1, 0] += 100.0
    np.savez_compressed(archive, **arrays)
    assert audit_native_ledger(archive, g, o, q, t) > 1e-9
