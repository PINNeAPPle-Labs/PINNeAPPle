"""Constitutive verification by probing: one surface, one flow direction, and flow only where it is allowed."""
import numpy as np
import pytest

from pinneapple_veriphysics import constitutive as C
from pinneapple_veriphysics.constitutive_reference import J2Material
from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS
from pinneapple_veriphysics.model_adapter import from_callable, from_stateful

MATERIAL = J2Material(E=210e9, nu=0.3, sigma_y0=250e6, H=5e9, C_kin=10e9)
UNIAXIAL = np.diag([1.0, -0.5, -0.5]) / np.sqrt(1.5)
SHEAR = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / np.sqrt(2.0)


def _deviator(a):
    return a - np.trace(a) / 3.0 * np.eye(3)


def toy_model(*, r0: float = 250e6, mu: float = 80e9, anisotropy: float = 0.0,
              flow: str = "associated", threshold: bool = True):
    """A minimal deviatoric elastoplastic model with a switch for each thing the checks are meant to detect."""
    fixed = UNIAXIAL

    def step(state, x):
        strain = np.asarray(x, dtype=float).reshape(3, 3)
        eps_p = np.asarray(state["eps_p"], dtype=float)
        stress = 2.0 * mu * (strain - eps_p)
        eta = _deviator(stress)
        norm = float(np.linalg.norm(eta))
        direction = eta / norm if norm > 0 else np.zeros((3, 3))
        yield_stress = r0 * (1.0 + anisotropy * abs(direction[0, 0]))
        f = norm - yield_stress
        if f > 0 or not threshold:
            step_size = (f if threshold else norm) / (3.0 * mu)
            eps_p = eps_p + step_size * (direction if flow == "associated" else fixed)
            stress = 2.0 * mu * (strain - eps_p)
        return {"eps_p": eps_p, "strain": strain}, stress.reshape(-1)

    return from_stateful(step, input_names=[f"strain{i}" for i in range(9)],
                         output_names=[f"stress{i}" for i in range(9)],
                         state_names=("eps_p", "strain"), framework="toy")


def _initial(n: int = 2) -> dict:
    return {name: np.zeros((3, 3)) for name in ("eps_p", "strain")[:n]}


def test_the_reference_law_has_one_surface_one_flow_direction_and_no_flow_inside():
    model = MATERIAL.as_model()
    report = C.constitutive_report(model, state=MATERIAL.initial_state(), steps=40)
    assert report.status == PASS, report.render()
    yield_check = next(r for r in report.results if r.name == "Yield surface consistency")
    assert yield_check.value < 1e-12                      # every direction yields at the same deviatoric stress
    assert yield_check.message.count("yielded") > 0
    assert "2.04743e+08" in yield_check.message            # sqrt(2/3) * 250 MPa, the von Mises value


def test_a_direction_dependent_surface_fails_the_consistency_check():
    isotropic = toy_model(anisotropy=0.0)
    anisotropic = toy_model(anisotropy=0.3)
    state = _initial()
    good = C.yield_surface(isotropic, state=state, steps=40)
    bad = C.yield_surface(anisotropic, state=state, steps=40)
    assert good.status == PASS and good.value < 1e-12
    assert bad.status == FAIL and bad.value > 0.05


def test_flow_that_is_not_normal_to_the_surface_is_measured_in_degrees():
    associated = toy_model(flow="associated")
    fixed = toy_model(flow="fixed")
    state = _initial()
    ok = C.flow_rule(associated, direction=SHEAR, state=state, steps=40)
    wrong = C.flow_rule(fixed, direction=SHEAR, state=state, steps=40)
    assert ok.status == PASS and ok.value < 1e-3
    assert wrong.status == FAIL and wrong.value > 45.0
    assert wrong.unit == "degrees"


def test_flow_inside_the_surface_breaks_complementarity():
    with_threshold = toy_model(threshold=True)
    without = toy_model(threshold=False)
    state = _initial()
    ok = C.kuhn_tucker(with_threshold, state=state, elastic_amplitude=1e-4, plastic_amplitude=2e-3)
    bad = C.kuhn_tucker(without, state=state, elastic_amplitude=1e-4, plastic_amplitude=2e-3)
    assert ok.status == PASS
    assert bad.status == FAIL and bad.value > 0.02


def test_a_stateless_model_gets_the_surface_check_and_not_run_for_the_other_two():
    linear = from_callable(lambda x: 2.0e9 * x, input_names=[f"s{i}" for i in range(9)],
                           output_names=[f"t{i}" for i in range(9)])
    report = C.constitutive_report(linear)
    statuses = {r.name: r.status for r in report.results}
    assert statuses["Yield surface consistency"] == NOT_RUN        # never leaves the elastic line
    assert statuses["Flow rule normality"] == NOT_RUN
    assert statuses["Kuhn-Tucker complementarity"] == NOT_RUN
    assert report.coverage == 0.0 and report.status == NOT_RUN


def test_a_model_without_a_declared_plastic_state_is_not_judged_on_one():
    def step(state, x):
        return {"other": np.asarray(state["other"], dtype=float) + 1.0}, np.asarray(x, dtype=float)

    model = from_stateful(step, input_names=("x",), output_names=("x",), state_names=("other",))
    result = C.flow_rule(model, state={"other": np.zeros(1)})
    assert result.status == NOT_RUN and "does not declare 'eps_p'" in result.message


def test_deviatoric_directions_are_unit_trace_free_and_reproducible():
    first = C.deviatoric_directions(6, seed=3)
    second = C.deviatoric_directions(6, seed=3)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_allclose(a, b)
        assert np.trace(a) == pytest.approx(0.0, abs=1e-12)
        assert np.sqrt(np.sum(a * a)) == pytest.approx(1.0)
    assert len(C.deviatoric_directions(9)) == 9


def test_probe_path_keeps_every_state_and_refuses_a_wrong_shape():
    probe = C.probe_path(MATERIAL.as_model(), np.array([np.zeros((3, 3)), np.diag([1e-3, 0, 0])]),
                         state=MATERIAL.initial_state())
    assert probe.stress.shape == (2, 3, 3) and len(probe.states) == 2
    with pytest.raises(ValueError, match="must be"):
        C.probe_path(MATERIAL.as_model(), np.zeros((2, 2)))
