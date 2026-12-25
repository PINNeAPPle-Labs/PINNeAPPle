from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_warm_water_storage import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_warm_water_storage import (
    WaterStorageConfig,
    audit,
    solve,
)


def test_adiabatic():
    c = WaterStorageConfig(
        outer_h_w_m2_k=0, end_u_w_m2_k=0, top_delta_k=0, insulation_initial_rise_k=22
    )
    d = audit(c, solve(c))
    assert d["ambient_loss_j"] == 0
    assert abs(d["mean_water_rise_k"] - 22) < 1e-10
    assert abs(d["mean_insulation_rise_k"] - 22) < 1e-10


def test_energy():
    c = WaterStorageConfig()
    d = audit(c, solve(c))
    for k in (
        "local_energy_relative",
        "global_energy_relative",
        "water_energy_relative",
        "insulation_energy_relative",
        "step_energy_relative",
        "bounds_relative",
    ):
        assert d[k] < 1e-9
    assert 0 < d["ambient_loss_j"] < d["initial_stored_j"]
    assert d["water_wall_transfer_j"] > 0


def test_two_node_order():
    c = WaterStorageConfig(nr=1, nz=1, steps=80, top_delta_k=0)
    a = audit(c, solve(c))
    b = audit(replace(c, steps=160), solve(replace(c, steps=160)))
    assert a["two_node_relative_l2"] / b["two_node_relative_l2"] > 1.8


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["water_wall_flux_w"][0, 0] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="flux history"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["finest_mesh_time_changes"]["space.mean_water_rise_k"]["pass"]
    assert r["two_node_time_orders"][-1] > 0.9
