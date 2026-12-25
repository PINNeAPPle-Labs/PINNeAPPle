from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_stepped_transient_solid import (
    audit_native,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_stepped_transient_solid import (
    TransientSolidConfig,
    audit,
    solve,
)


def test_uniform():
    c = TransientSolidConfig(mode="uniform")
    d = audit(c, solve(c))
    assert d["uniform_error"] < 1e-10
    assert d["boundary_out_j"] == 0


def test_actual_transient():
    c = TransientSolidConfig()
    r = solve(c)
    d = audit(c, r)
    for k in (
        "local_energy_relative",
        "global_energy_relative",
        "step_energy_relative",
        "negativity_relative",
        "peak_order_relative",
        "integral_bound_relative",
    ):
        assert d[k] < 1e-9
    assert d["boundary_out_j"] > 0
    assert d["supplied_j"] > d["stored_change_j"]
    assert d["peak_rise_k"] > r["history_k"][-1].max()


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["boundary_flux_w"][0, 0] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="boundary history"):
        audit_native(p, {}, {}, q, y)


def test_slab_orders():
    c = TransientSolidConfig(mode="slab", n=4, steps_half=20)
    a = audit(c, solve(c))
    b = audit(replace(c, steps_half=40), solve(replace(c, steps_half=40)))
    assert 1.8 < a["semidiscrete_relative_l2"] / b["semidiscrete_relative_l2"] < 2.1
    d = audit(replace(c, n=8), solve(replace(c, n=8)))
    assert 3.8 < a["space_only_relative_l2"] / d["space_only_relative_l2"] < 4.2


def test_small_step_refinement():
    c = TransientSolidConfig(n=2, steps_half=20)
    a = audit(c, solve(c))
    b = audit(replace(c, steps_half=40), solve(replace(c, steps_half=40)))
    assert abs(a["mean_final_rise_k"] - b["mean_final_rise_k"]) / b["mean_final_rise_k"] < 0.05
