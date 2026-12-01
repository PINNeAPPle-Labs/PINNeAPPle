"""Bring your own model: the adapter contract, the derivatives it can prove, and what it refuses to claim."""
import numpy as np
import pytest

from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS
from pinneapple_veriphysics.model_adapter import (
    ModelContract,
    check_model,
    from_callable,
    from_stateful,
    from_torch,
)


def _quadratic(x):
    return np.column_stack([np.sum(x**2, axis=1), np.sum(x, axis=1)])


def test_contract_rejects_units_for_names_that_do_not_exist():
    with pytest.raises(ValueError, match="units declared for names"):
        ModelContract(input_names=("x",), output_names=("y",), units={"z": "Pa"})
    with pytest.raises(ValueError, match="input and output names"):
        ModelContract(input_names=(), output_names=("y",))
    with pytest.raises(ValueError, match="gradient_source"):
        ModelContract(input_names=("x",), output_names=("y",), gradient_source="magic")


def test_callable_adapter_normalises_shapes_and_refuses_to_lie_about_outputs():
    model = from_callable(_quadratic, input_names=("x", "y"), output_names=("r2", "s"))
    assert model.predict([[1.0, 2.0]]).shape == (1, 2)
    assert model.predict([1.0, 2.0]).shape == (1, 2)          # a single row is accepted
    with pytest.raises(ValueError, match="returned 1 output"):
        from_callable(lambda x: np.sum(x, axis=1), input_names=("x", "y"), output_names=("a", "b")).predict(
            [[1.0, 2.0]])


def test_central_differences_match_the_closed_form_derivative():
    model = from_callable(_quadratic, input_names=("x", "y"), output_names=("r2", "s"))
    jac = model.jacobian([[1.0, 2.0]])
    assert jac.shape == (1, 2, 2)
    np.testing.assert_allclose(jac[0, 0], [2.0, 4.0], rtol=1e-6)
    np.testing.assert_allclose(jac[0, 1], [1.0, 1.0], rtol=1e-6)


def test_check_model_passes_a_well_behaved_black_box_and_says_what_it_could_not_check():
    model = from_callable(_quadratic, input_names=("x", "y"), output_names=("r2", "s"),
                          units={"x": "-", "y": "-", "r2": "-", "s": "-"})
    report = check_model(model, np.array([[1.0, 2.0], [0.5, -1.0]]))
    by_name = {r.name: r for r in report.results}
    assert by_name["output shape"].status == PASS
    assert by_name["finite outputs"].status == PASS
    assert by_name["units declared"].status == PASS
    assert by_name["analytic gradient against finite differences"].status == NOT_RUN
    assert by_name["stateful protocol"].status == NOT_RUN
    assert report.coverage == pytest.approx(4 / 6) and report.status == PASS


def test_check_model_catches_a_model_that_returns_non_finite_values():
    model = from_callable(lambda x: np.full((len(x), 1), np.nan), input_names=("x",), output_names=("y",))
    report = check_model(model, [[1.0]])
    assert report.status == FAIL
    assert next(r for r in report.results if r.name == "finite outputs").status == FAIL


def test_check_model_audits_an_analytic_gradient_against_finite_differences():
    contract = ModelContract(input_names=("x",), output_names=("y",), gradient_source="analytic")

    def wrong_jacobian(x):
        return np.zeros((len(x), 1, 1))     # claims the derivative is zero: the audit must say no

    from pinneapple_veriphysics.model_adapter import PhysicsModel
    model = PhysicsModel(lambda x: (x**2), contract=contract, jacobian=wrong_jacobian)
    report = check_model(model, [[1.0], [2.0]])
    gradient = next(r for r in report.results if r.name.startswith("analytic gradient"))
    assert gradient.status == FAIL and gradient.value > 1e-3


def test_a_stateful_model_is_only_reachable_through_step():
    def step(state, x):
        total = state["total"] + x.sum(axis=1)
        return {"total": total}, total.reshape(-1, 1)

    model = from_stateful(step, input_names=("x",), output_names=("y",), state_names=("total",))
    assert not model.can_predict
    with pytest.raises(NotImplementedError, match="only reachable through step"):
        model.predict([[1.0]])
    state, out = model.step({"total": np.zeros(1)}, [[2.0]])
    np.testing.assert_allclose(state["total"], [2.0])
    np.testing.assert_allclose(out, [[2.0]])

    report = check_model(model, np.array([[1.0], [2.0]]))
    assert {r.name: r.status for r in report.results}["stateful protocol"] == PASS
    assert report.coverage == pytest.approx(1 / 6)          # only the stateful protocol ran


def test_step_that_drops_a_state_variable_is_refused():
    def step(state, x):
        return {}, x

    model = from_stateful(step, input_names=("x",), output_names=("y",), state_names=("s",))
    with pytest.raises(ValueError, match="dropped state"):
        model.step({"s": np.zeros(1)}, [[1.0]])


def test_study_model_bridge_keeps_the_names_and_the_units():
    from pinneapple_analysis.study_models import StudyModel
    from pinneapple_veriphysics.model_adapter import from_study_model

    study = StudyModel.from_function(lambda x: x[:, :1] * 2.0, input_names=("u",), output_names=("y",),
                                     units={"u": "m/s", "y": "Pa"}, name="clamp")
    model = from_study_model(study)
    assert model.contract.input_names == ("u",) and model.contract.units["y"] == "Pa"
    assert model.contract.gradient_source == "finite differences"
    assert model.predict([[3.0]])[0, 0] == pytest.approx(6.0)


def test_torch_adapter_exposes_an_analytic_gradient():
    torch = pytest.importorskip("torch")

    module = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    with torch.no_grad():
        module[0].weight.copy_(torch.tensor([[2.0, -1.0]]))
    model = from_torch(module, input_names=("x", "y"), output_names=("f",))
    assert model.contract.gradient_source == "analytic"
    np.testing.assert_allclose(model.jacobian([[1.0, 1.0]])[0, 0], [2.0, -1.0], rtol=1e-6)
    report = check_model(model, [[1.0, 2.0], [0.5, 0.5]])
    gradient = next(r for r in report.results if r.name.startswith("analytic gradient"))
    assert gradient.status == PASS, gradient.render()
