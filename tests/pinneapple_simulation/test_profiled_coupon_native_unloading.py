"""A native material coupon must not clip extrapolated plastic strain."""

import numpy as np
import pytest

from examples.industrial_lpm.advanced_mechanics import (
    coupon_deck,
    coupon_replay_with_ramped_reaction,
    read_coupon_integration_peeq,
    simulate_native,
)

GEOMETRY = {"length_m": 0.05, "grip_width_m": 0.0105, "depth_m": 0.0095, "gauge_ratio": 0.7}
OPERATING = {
    "young_modulus_pa": 2e9,
    "poisson_ratio": 0.285,
    "yield_stress_pa": 1e7,
    "hardening_modulus_pa": 1e8,
    "peak_compression": 0.014,
}


def test_measured_reaction_ramp_and_complete_positive_integration_records():
    deck, mesh, tip, _ = coupon_deck(GEOMETRY, OPERATING)
    replay = coupon_replay_with_ramped_reaction(deck, tip, np.full(len(tip), -1.0))
    assert "*AMPLITUDE, NAME=UNLOADING\n0., 1., 1., 0." in replay
    assert "*CLOAD, AMPLITUDE=UNLOADING" in replay and "*BOUNDARY, OP=NEW" in replay
    block = "equivalent plastic strain (elem, integ.pnt.,pe)for set COUPON and time 1.0\n"
    block += "\n".join(f"1 {i} {i / 100}" for i in range(1, 9))
    field = read_coupon_integration_peeq(block, 1, np.array([1.0]))
    assert field.shape == (1, 1, 8)
    assert field.min() > 0
    with pytest.raises(ValueError):
        read_coupon_integration_peeq(block.replace("1 8 0.08", "1 7 0.08"), 1, np.array([1.0]))
    with pytest.raises(ValueError):
        read_coupon_integration_peeq(block.replace("1 8 0.08", "1 8 -0.08"), 1, np.array([1.0]))


def test_native_ramped_free_unload_and_cell_queries(tmp_path):
    from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable

    if not ccx_executable():
        pytest.skip("CalculiX runtime is not installed")
    pytest.importorskip("pinneapple_simulation.external_solvers.calculix.native")
    folder = tmp_path / "coupon"
    m, q, t = simulate_native("elastoplastic_profiled_coupon", GEOMETRY, OPERATING, folder)
    assert q.shape == (len(m.cells), 3) and t.shape == (len(m.cells), 2)
    with np.load(folder / "native_fields.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(t[:, 1], z["native_integration_peeq"][-1].mean(1))
        assert t[:, 1].min() >= 0 and t[:, 1].max() > 0
        assert abs(z["tip_force_n"][-1]) < 0.01 * np.max(abs(z["tip_force_n"]))
