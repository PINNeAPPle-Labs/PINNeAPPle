"""Actual CalculiX optional reference, signed loads and strict canonical scope."""
from dataclasses import replace

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_simulation.external_solvers.calculix.reference import run_box_reference
from pinneapple_simulation.external_solvers.calculix.runner import ccx_backend
from pinneapple_simulation.numerical_solvers.problem_runner import _run_reference_solver


@pytest.fixture
def native_ccx():
    if ccx_backend() != "native":
        pytest.skip("native CalculiX binary required for independent execution")


def test_unsupported_scope():
    with pytest.raises(pp.MethodNotAvailable, match="canonical"):
        pp.solve("plane_stress_2d", method="calculix")
    with pytest.raises(pp.MethodNotAvailable):
        pp.solve("linear_elasticity_3d", method="calculix", ctx={"body_force_fn": lambda x: x})


def test_native_axial_patch_and_outside_rejection(native_ccx, tmp_path):
    p = pp.PhysicalProblem.from_preset("linear_elasticity_3d", nu=0.)
    p = replace(p, conditions=tuple(replace(c, value_fn=lambda X, ctx: np.tile([1000., 0., 0.], (len(X), 1)))
                                   if c.name == "traction" else c for c in p.conditions))
    sol = pp.solve(p, method="calculix", n=3, workdir=tmp_path)
    pts = np.array([[0., 0., 0.], [.4, .3, .7], [1., .5, .5]])
    y = sol.predict(pts)
    np.testing.assert_allclose(y[:, 0], 1000*pts[:, 0]/210e9, rtol=5e-5, atol=1e-12)
    np.testing.assert_allclose(y[:, 1:], 0., atol=1e-12)
    np.testing.assert_allclose(sol.info["applied_force_n"], [1000., 0., 0.])
    assert sol.info["force_balance_relative"] < 1e-6
    with pytest.raises(ValueError, match="outside"):
        sol.predict([[1.1, .5, .5]])
    with pytest.raises(pp.MethodNotAvailable, match="empty"):
        pp.solve(p, method="calculix", n=3, workdir=tmp_path)


def test_native_transverse_default_and_reference_route(native_ccx):
    p = pp.PhysicalProblem.from_preset("linear_elasticity_3d")
    sol = pp.solve(p, method="reference", solver_config={"name": "calculix", "params": {"n": 3}})
    assert sol.info["solver"] == "calculix" and sol.method == "reference"
    assert sol.predict([[1., .5, .5]])[0, 2] < 0
    assert np.allclose(sol.predict([[0., .3, .7], [0., .5, .5]]), 0.)
    np.testing.assert_allclose(sol.info["applied_force_n"], [0, 0, -1000])
    assert sol.info["force_balance_relative"] < 1e-6
    ref = _run_reference_solver(p.to_pde_spec(), {"name": "calculix", "params": {"n": 3}}, np.random.default_rng(1))
    assert ref is not None and ref["uz"].shape == (4, 4, 4)
    assert _run_reference_solver(p.to_pde_spec(), {"name": "calculix", "params": {"ctx": {"load_z": 3}}}, np.random.default_rng(1)) is None


def test_missing_backend_and_nonuniform_traction_fail_closed(monkeypatch):
    p = pp.PhysicalProblem.from_preset("linear_elasticity_3d")
    monkeypatch.setattr("pinneapple_simulation.external_solvers.calculix.reference.ccx_backend", lambda: None)
    with pytest.raises(NotImplementedError, match="backend unavailable"):
        run_box_reference(p.to_pde_spec(), n=2)
    p = replace(p, conditions=tuple(replace(c, value_fn=lambda X, ctx: np.column_stack([X[:, 1], 0*X[:, 0], 0*X[:, 0]]))
                                   if c.name == "traction" else c for c in p.conditions))
    with pytest.raises(NotImplementedError, match="uniform"):
        run_box_reference(p.to_pde_spec(), n=2)
