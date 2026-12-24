"""Black–Scholes call reference: numerical scheme against independent closed form."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

import pinneapple as pp
from pinneapple_physics.pde_environment import get_preset
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset


def _exact(S, tau, sigma=.2, r=.05, K=100.):
    S, tau = np.broadcast_arrays(np.asarray(S, float), np.asarray(tau, float))
    result = np.maximum(S-K, 0)
    valid = (S > 0) & (tau > 0)
    s, t = S[valid], tau[valid]
    d1 = (np.log(s/K)+(r+.5*sigma**2)*t)/(sigma*np.sqrt(t))
    result[valid] = s*ndtr(d1)-K*np.exp(-r*t)*ndtr(d1-sigma*np.sqrt(t))
    return result


def test_numerical_convergence_and_boundaries():
    spec = get_preset("black_scholes_1d")
    errors = []
    for n in (61, 121, 241):
        out = FDMSolver(nx=n, nt=n).solve_from_spec(spec)
        assert out.extras["method"] == "crank_nicolson_bs"
        S, tau = (out.extras["coords"][k] for k in ("S", "tau"))
        result = out.result.numpy()
        assert result.shape == (n, n+1)
        assert tau[0] == 0 and tau[-1] == 1
        np.testing.assert_allclose(result[:, 0], np.maximum(S-100, 0), atol=1e-6)
        assert np.max(np.abs(result[0])) == 0
        np.testing.assert_allclose((3*result[-1]-4*result[-2]+result[-3])/(2*(S[1]-S[0])), 1, atol=1e-4)
        mask = S <= 200
        errors.append(np.max(np.abs(result[mask, -1]-_exact(S[mask], np.ones(mask.sum())))))
    assert errors[1] < .4*errors[0]
    assert errors[2] < .4*errors[1]
    assert errors[-1] < .02


def test_public_reference_and_reference_training_samples():
    sol = pp.solve("black_scholes_1d", method="reference")
    assert sol.info["solver"] == "fdm"
    assert len(sol.grid["S"]) == 500 and len(sol.grid["tau"]) == 201
    pts = np.array([[100., .5], [120., 1.], [75., .5]])
    np.testing.assert_allclose(sol.predict(pts)[:, 0], _exact(*pts.T), atol=.02)
    spec = get_preset("black_scholes_1d")
    batch = generate_pinn_dataset(spec, n_col=8, n_ic=4, n_bc=4, n_data=100)
    x, y = np.asarray(batch["x_data"]), np.asarray(batch["y_data"])
    assert x.shape == (100, 2) and y.shape == (100, 1)
    assert np.ptp(x[:, 1]) > .5
    np.testing.assert_allclose(y[:, 0], _exact(*x.T), atol=.025)


def test_rejects_unsupported_conditions():
    spec = get_preset("black_scholes_1d")
    wrong_bc = replace(spec.conditions[-1], value_fn=lambda X, ctx: np.zeros((len(X), 1)))
    wrong = replace(spec, conditions=(*spec.conditions[:-1], wrong_bc))
    with pytest.raises(NotImplementedError, match="does not implement"):
        FDMSolver(nx=61, nt=60).solve_from_spec(wrong)


@pytest.mark.parametrize("params", [{"sigma": np.nan}, {"sigma": -1}, {"K": 0}, {"r": np.inf}])
def test_invalid_parameters_refused(params):
    spec = get_preset("black_scholes_1d")
    spec = replace(spec, pde=replace(spec.pde, params={**spec.pde.params, **params}))
    with pytest.raises(NotImplementedError, match="Black–Scholes"):
        FDMSolver(nx=61, nt=60).solve_from_spec(spec)


def test_public_grid_override_and_drift_scope():
    sol = pp.solve("black_scholes_1d", method="reference",
                   solver_config={"params": {"nx": 61, "nt": 60, "nS": 100, "ntau": 100}})
    assert len(sol.grid["S"]) == 61 and len(sol.grid["tau"]) == 61
    spec = get_preset("black_scholes_1d", sigma=.01, r=.3)
    with pytest.raises(NotImplementedError, match="drift dominated"):
        FDMSolver(nx=61, nt=60).solve_from_spec(spec)
