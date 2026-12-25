"""Dimensionless Arena reference compatibility tests."""

from benchmarks.industrial.tgv_arena_contract.run import (
    integrate,
    original_protocol,
    time_study,
)


def test_default_arena_protocol():
    m, _ = original_protocol()
    assert m["collocation_count"] == 4000
    assert m["bc_count"] == 800
    assert m["ic_count"] == 800
    assert m["eval_count"] == 4805
    assert m["autograd_pde_loss"] < 1e-15
    assert m["exact_eval_relative"] < 1e-6
    assert m["boundary_relative"] < 1e-6
    assert m["ic_relative"] < 1e-6
    assert m["extra_exact_tuple_overlap"] == 0
    assert not m["original_group_holdout"]


def test_periodic_reference_mesh_convergence():
    a, _ = integrate(16)
    b, _ = integrate(32)
    assert a["velocity_l2"] / b["velocity_l2"] > 3.9
    assert a["pressure_l2"] / b["pressure_l2"] > 3.9
    assert b["divergence"] < 1e-10
    assert b["pressure_poisson_l2"] < 1e-10
    assert b["semidiscrete_l2"] < 1e-8
    assert b["enstrophy_growth"] == 0


def test_independent_temporal_limit():
    a = time_study()
    assert all(a[i]["error"] > a[i + 1]["error"] for i in range(len(a) - 1))
    assert 1.9 < a[-2]["error"] / a[-1]["error"] < 2.1
