from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_solid_heat_opening import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_solid_heat_opening import (
    SolidHeatConfig,
    audit,
    solve,
)


def test_analytic_slab():
    c = SolidHeatConfig(opening=False)
    d = audit(c, solve(c))
    assert d["slab_relative_l2"] < 0.03
    assert d["opening_wall_w"] == 0
    refined = replace(c, n=8)
    assert audit(refined, solve(refined))["slab_relative_l2"] < d["slab_relative_l2"] / 3.9


def test_solid_heat_ledger():
    c = SolidHeatConfig()
    d = audit(c, solve(c))
    for k in (
        "volume_relative",
        "source_relative",
        "local_balance_relative",
        "global_balance_relative",
        "energy_identity_relative",
        "negativity_relative",
    ):
        assert d[k] < 1e-9
    assert d["opening_wall_w"] > 0
    control = replace(c, inner_h=0)
    assert d["peak_rise_k"] < audit(control, solve(control))["peak_rise_k"]


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["source_w"][0] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="source/flux mismatch"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["slab_observed_orders"][-1] > 1.95
    assert r["finest_mesh_change"]["mean_rise_k"]["pass"]
    assert (
        r["cases"]["stronger_exchange"]["opening_wall_w"]
        > r["cases"]["opening_6"]["opening_wall_w"]
    )
