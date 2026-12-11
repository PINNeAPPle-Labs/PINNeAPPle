"""Which architecture does what: the ELM is refused where it cannot be trained, PIELM is not the closed-form solver,
and the two things called X-TFC have different names.

Three claims that used to be false, each measured here rather than asserted:

* ``pp.solve(..., "pinn", architecture="elm")`` returned ``u = 0`` everywhere. The ELM freezes every parameter
  (``W_out`` is written by ``fit()`` alone), so Adam over an empty parameter list is a no-op and the loss history
  looked like a run that had converged. It now raises, and the message names the path that does fit a readout.
* the ``PIELM`` class in the architecture registry is a data-fit ELM; the published PIELM (constraints + residual
  rows solved by least squares) is ``solve_xtfc(..., constraints="rows")``, whose linear solve recovers a polynomial
  exactly -- the reference used here.
* the model-registry key is ``xtfc_pinn``. The X-TFC that was reproduced against published tables is the *solver*
  ``xtfc_pde`` / ``xtfc_general`` (catalog S8). The old ``xtfc`` / ``extreme_tfc`` keystrokes keep resolving, and this
  test says so instead of leaving the collision undocumented.
"""
from __future__ import annotations

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_neural.architectures.reservoir_computing.elm import ExtremeLearningMachine
from pinneapple_simulation.numerical_solvers.xtfc_general import Constraint, XTFCProblem, solve_xtfc


# ------------------------------------------------------------------ the ELM is refused where it cannot train
def test_elm_is_refused_by_the_gradient_training_path_and_the_error_names_the_fix():
    """The regression: this call used to return the zero field with a loss history that looked like a run."""
    with pytest.raises(NotImplementedError) as err:      # pinneapple_core.errors.NotSupported
        pp.solve("burgers_1d", "pinn", architecture="elm", epochs=1, n_collocation=64)
    message = str(err.value)
    assert "no trainable parameter" in message
    assert "constraints='rows'" in message, "the fix has to name the closed-form path that fits a readout"


def test_elm_has_nothing_for_gradient_descent_to_move():
    """Why the guard fires: every parameter, including the readout, is frozen until ``fit`` writes it."""
    torch = pytest.importorskip("torch")
    model = ExtremeLearningMachine(in_dim=2, out_dim=1, hidden_dim=8)
    assert [p for p in model.parameters() if p.requires_grad] == []
    model.fit(torch.randn(20, 2), torch.zeros(20, 1))
    assert [p for p in model.parameters() if p.requires_grad] == [], "fit writes the readout; it does not unfreeze it"


def test_elm_ridge_readout_solves_its_normal_equations():
    """The ELM itself is a correct textbook ELM: ``(H'H + l2 I) W_out = H'y`` inside the solve tolerance."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    # 200 rows against 16 hidden units and a real l2: the system stays well conditioned, so the identity is
    # checked and not the float32 residual of a singular one
    x = torch.tensor(rng.normal(size=(200, 3)), dtype=torch.float32)
    y = (x[:, :1] ** 2) - x[:, 1:2]
    model = ExtremeLearningMachine(in_dim=3, out_dim=1, hidden_dim=16, l2=1e-4).fit(x, y)

    def features(z):
        return torch.tanh(z @ model.W + model.b)

    h = features(x)
    lhs = (h.T @ h + 1e-4 * torch.eye(16)) @ model.W_out
    assert torch.allclose(lhs, h.T @ y, rtol=1e-4, atol=1e-3)
    assert torch.allclose(model(x).y, h @ model.W_out, rtol=1e-5, atol=1e-6), "forward is the readout on H, no more"


def test_a_trainable_architecture_still_trains():
    """The guard must not swallow the architectures that do have a readout to train: PIELM's ``Beta`` is one."""
    with pytest.warns(UserWarning, match="n_layers"):
        sol = pp.solve("burgers_1d", "pinn", architecture="pielm", hidden_dim=16, n_layers=2, epochs=2,
                       n_collocation=64)
    assert sol.info["n_parameters"] == 2 * 16 + 16 + 16      # W (16 x 2 coords), b and Beta: the readout is a parameter
    grid = np.column_stack([np.linspace(-1, 1, 25), np.full(25, 0.5)])
    values = np.asarray(sol.predict(grid)).ravel()
    assert np.all(np.isfinite(values)) and np.any(values != 0.0), "a trained PIELM is not the zero field"


# ------------------------------------------------------------------ PIELM proper is the rows-mode solve
def test_pielm_proper_is_the_rows_mode_and_recovers_a_polynomial_exactly():
    """The reference: the linear problem's exact solution is a polynomial of the basis's own degree."""
    problem = XTFCProblem([(0.0, 1.0)], {"y": [Constraint(0, 0.0), Constraint(0, 1.0)]},
                          {"y": lambda X: 1.0 + X[:, 0]},                                  # h satisfies the data
                          lambda X, D: D[("y", (2,))],                                     # y'' = 0
                          [("y", (2,))], linear=True)
    points = np.linspace(0.0, 1.0, 40)[:, None]
    result = solve_xtfc(problem, points, n_neurons=40, constraints="rows", seed=0)
    y = np.asarray(result.predict(points)).ravel()
    assert np.abs(y - (1.0 + points.ravel())).max() < 1e-8


# ------------------------------------------------------------------ one name per thing
def test_the_two_xtfcs_have_distinct_names_and_the_old_ones_still_resolve():
    import pinneapple_neural.architectures.pinns.xtfc as architecture_module
    from pinneapple_neural.architectures.pinns.registry import _REGISTRY
    from pinneapple_simulation.numerical_solvers.registry import SolverRegistry, register_all

    assert _REGISTRY["xtfc_pinn"] is architecture_module.XTFC
    assert _REGISTRY["xtfc"] is architecture_module.XTFC, "the old keystroke keeps resolving"
    assert _REGISTRY["extreme_tfc"] is architecture_module.XTFC

    register_all()
    assert "xtfc_pde" in SolverRegistry.list(), "the measured X-TFC is the solver, under its own name"
    assert "xtfc_pinn" not in SolverRegistry.list(), "the architecture is not a solver"
