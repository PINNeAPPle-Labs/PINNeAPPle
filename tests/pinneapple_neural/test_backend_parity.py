"""Two engines, one number: the JAX backend is held to torch's arithmetic, not merely to convergence (#3452).

What is under test, and why it is not the same thing the backend tests check:

* ``tests/pinneapple_neural/test_problem_backends.py`` checks that one problem trains on each engine and that every
  artifact reloads. That is a test of *plumbing*, and it passes for two engines that compute different physics.
* this file checks that the physics is the same: one parameter tree, one set of points, one residual written once, and
  every loss term, every parameter gradient and the forward field compared element by element in float64.

The last test is the one that keeps the others honest: a deliberately wrong engine must make ``parity`` say DIFFERS.
A comparison that always agrees is not a comparison.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_neural.backend_parity import ParityReport, parity
from pinneapple_neural.residual_engines import (
    TorchMLEngine,
    get_engine,
    n_layers_of,
)
from pinneapple_tools.benchmark_suite.cases import get_case

pytest.importorskip("torch")

CASE_ID = "02"                                   # heat_2d: a parabolic residual, so the second derivative is used


@pytest.fixture(scope="module")
def problem():
    built, X, exact = get_case(CASE_ID).build()
    return built


def _skip_without_jax() -> None:
    pytest.importorskip("jax")


# ---------------------------------------------------------------------------------------- the engines
def test_the_engines_are_registered_and_an_unknown_one_is_refused_with_the_list():
    assert get_engine("torch").name == "torch"
    assert get_engine("JAX").name == "jax"                      # the name is normalised, not case-sensitive
    with pytest.raises(KeyError, match="unknown engine"):
        get_engine("tensorflow")


def test_the_forward_pass_is_one_definition_over_two_engines():
    _skip_without_jax()
    tree = {"layer0_w": np.array([[1.0, -2.0], [0.5, 0.25]]), "layer0_b": np.array([0.1, -0.2]),
            "layer1_w": np.array([[1.5], [-0.5]]), "layer1_b": np.array([0.3])}
    x = np.array([[0.0, 1.0], [0.5, -0.5], [1.0, 1.0]])
    torch_y = get_engine("torch").to_numpy(get_engine("torch").forward(
        get_engine("torch").params_from_numpy(tree), get_engine("torch").asarray(x)))
    jax_y = get_engine("jax").to_numpy(get_engine("jax").forward(
        get_engine("jax").params_from_numpy(tree), get_engine("jax").asarray(x)))
    assert torch_y.shape == (3, 1)
    assert jax_y == pytest.approx(torch_y, rel=1e-14, abs=1e-14)


def test_the_two_engines_take_the_same_derivatives_of_the_same_network():
    _skip_without_jax()
    rng = np.random.default_rng(4)
    tree = {"embed_b": rng.normal(size=(2, 3)) * 0.5}
    d_in = 6
    for i, width in enumerate((5, 5)):
        tree[f"layer{i}_w"] = rng.normal(size=(d_in, width)) * 0.3
        tree[f"layer{i}_b"] = rng.normal(size=width) * 0.1
        d_in = width
    tree["layer2_w"] = rng.normal(size=(d_in, 1)) * 0.3
    tree["layer2_b"] = np.zeros(1)
    x = rng.uniform(-0.5, 0.5, size=(6, 2))

    out = {}
    for name in ("torch", "jax"):
        engine = get_engine(name)
        jac, hess = engine.jac_hess(engine.params_from_numpy(tree), engine.asarray(x))
        out[name] = (engine.to_numpy(jac), engine.to_numpy(hess))
    assert out["torch"][0].shape == (6, 1, 2) and out["torch"][1].shape == (6, 1, 2, 2)
    assert out["jax"][0] == pytest.approx(out["torch"][0], rel=1e-12, abs=1e-14)
    assert out["jax"][1] == pytest.approx(out["torch"][1], rel=1e-12, abs=1e-14)


def test_a_parameter_tree_with_no_weights_is_refused_by_name():
    with pytest.raises(ValueError, match="no layer weights"):
        n_layers_of({"embed_b": np.zeros((2, 4))})


def test_a_training_budget_passed_to_the_constructor_is_refused_and_sent_to_fit(problem):
    """``problem.backend("jax", epochs=300)`` used to store the budget and never read it: the run trained the defaults."""
    _skip_without_jax()
    with pytest.raises(TypeError, match="belong to fit"):
        problem.backend("jax", epochs=300)
    assert problem.backend("jax").fit(epochs=2, n_collocation=32).epochs == 2


# ---------------------------------------------------------------------------------------- the parity report
def test_the_two_engines_compute_the_same_loss_and_the_same_gradient(problem):
    _skip_without_jax()
    report = parity(problem, n_points=32, n_condition_points=24)
    assert isinstance(report, ParityReport)
    assert report.reference == "torch" and report.compared == "jax"
    assert report.agrees, report.table()
    assert report.max_relative_difference < 1e-12, report.worst()
    # the decomposition, not only the sum: the PDE term and every condition are compared separately
    assert set(report.terms) == {"pde", *[c.name for c in problem.conditions]}
    # and the step Adam would take, per parameter
    assert report.gradients and all("relative_difference" in block for block in report.gradients.values())
    assert report.versions["jax"] and report.versions["torch"]


def test_the_report_is_a_record_and_a_table(problem):
    _skip_without_jax()
    report = problem.parity(n_points=16, n_condition_points=16)
    record = report.as_dict()
    assert json.loads(json.dumps(record))["agrees"] is True          # JSON-able, no numpy leaking out
    assert record["schema"] == "pinneapple.backend_parity/1"
    assert "AGREES" in report.table() and "| quantity |" in report.table()
    assert "torch=" in str(report)


def test_a_deliberately_wrong_engine_makes_the_report_differ(problem):
    """The check has teeth: an engine whose gradients are off by 1e-4 is caught, and the report says where.

    The perturbation is applied to the *gradient only*, so the loss terms stay identical: the report has to notice a
    difference in the step Adam would take even when every value it could compare agrees. A comparison that only
    looked at the loss would pass this engine, and would be worthless.
    """
    _skip_without_jax()

    class WrongGradientTorch(TorchMLEngine):
        """Torch, with the parameter gradients scaled by ``1 + 1e-4`` (the loss is untouched)."""

        def value_and_grad(self, loss_fn, params, x):
            total, terms, grads = super().value_and_grad(loss_fn, params, x)
            return total, terms, {k: v * (1.0 + 1e-4) for k, v in grads.items()}

    report = parity(problem, n_points=16, n_condition_points=16,
                    engines={"torch": WrongGradientTorch(), "jax": get_engine("jax")})
    assert not report.agrees
    assert report.max_relative_difference == pytest.approx(1e-4, rel=1e-2)
    assert report.terms["pde"]["relative_difference"] == pytest.approx(0.0, abs=1e-14)   # the loss agrees
    assert report.total["relative_difference"] == pytest.approx(0.0, abs=1e-14)
    names = [name for name, _ in report.worst(5)]
    assert all(name.startswith("grad:") for name in names)                              # and the gradient does not


def test_parity_refuses_two_copies_of_the_same_engine(problem):
    with pytest.raises(ValueError, match="nothing to compare"):
        parity(problem, reference="jax", other="jax")


def test_parity_refuses_an_unknown_engine(problem):
    with pytest.raises(KeyError, match="unknown engine"):
        parity(problem, other="tensorflow")


def test_a_missing_engine_package_is_named_before_any_number_is_computed(problem, monkeypatch):
    import pinneapple_neural.problem_backends as pb

    monkeypatch.setattr(pb, "_installed", lambda name: (False, f"{name} is not installed (pip install {name})"))
    with pytest.raises(ImportError, match="parity needs both engines: torch is not installed"):
        parity(problem)


def test_parity_refuses_a_pde_kind_the_shared_residual_does_not_build():
    _skip_without_jax()
    import pinneapple as pp

    other = pp.PhysicalProblem.from_preset("reaction_diffusion_2d")
    assert str(other.pde.kind) not in ("heat_equation", "poisson", "laplace", "burgers", "inviscid_burgers")
    with pytest.raises(Exception) as info:
        parity(other)
    from pinneapple_neural.problem_backends import UnsupportedProblem

    assert isinstance(info.value, UnsupportedProblem)
    assert "residual for PDE kind" in str(info.value)


# ---------------------------------------------------------------------------------------- jit and vmap
def test_jit_changes_when_the_step_runs_and_not_what_it_computes(problem):
    """``jit=True`` is the default and the fast path; the numbers must not depend on it."""
    _skip_without_jax()
    compiled = problem.backend("jax").fit(epochs=6, n_collocation=64, seed=3, jit=True)
    eager = problem.backend("jax").fit(epochs=6, n_collocation=64, seed=3, jit=False)
    assert [row["train_total"] for row in compiled.history] == pytest.approx(
        [row["train_total"] for row in eager.history], rel=1e-6)
    assert "jit step" in compiled.notes and "eager step" in eager.notes
