"""Which fields a specification determines, decided structurally instead of guessed."""
from __future__ import annotations

import pytest

from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.identifiability import (
    Component,
    Identifiability,
    UnderDetermined,
    analyse,
    require_identifiable,
)
from pinneapple_physics.pde_environment.presets import get_preset, list_presets
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec


def _spec(fields, conditions=(), *, pde_fields=None, coords=("x", "y")):
    return ProblemSpec(
        name="synthetic",
        dim=len(coords),
        coords=tuple(coords),
        fields=tuple(fields),
        pde=PDETermSpec(kind="synthetic", fields=tuple(pde_fields if pde_fields is not None else fields),
                        coords=tuple(coords)),
        conditions=tuple(conditions),
    )


def _cond(name, kind, fields, **extra):
    return ConditionSpec(name=name, kind=kind, fields=tuple(fields), selector_type="tag",
                         selector={"tag": name}, value_fn=lambda x: 0.0, weight=1.0, **extra)


# -- the structural rule -----------------------------------------------------
def test_a_field_with_its_own_condition_is_determined():
    report = analyse(_spec(["T"], [_cond("wall", "dirichlet", ["T"])]))
    assert report.well_posed is True
    assert report.determined == ("T",)
    assert report.undetermined == ()


def test_a_field_nothing_constrains_and_nothing_couples_is_under_determined():
    report = analyse(_spec(["T"], [_cond("wall", "dirichlet", ["other"])]))
    assert report.well_posed is False
    assert report.undetermined == ("T",)
    assert "constrained by nothing" in report.components[0].reason


def test_a_field_is_closed_through_the_system_when_it_is_coupled_to_a_constrained_one():
    # the pressure in an incompressible solve has no boundary condition and is still determined
    report = analyse(
        _spec(["u", "v", "p"], [_cond("inlet", "dirichlet", ["u", "v"])], pde_fields=["u", "v", "p"])
    )
    assert report.well_posed is True
    assert set(report.determined) == {"u", "v", "p"}
    assert len(report.components) == 1


def test_a_component_with_one_condition_and_several_fields_says_so_in_a_note():
    report = analyse(_spec(["u", "v", "p"], [_cond("inlet", "dirichlet", ["u"])], pde_fields=["u", "v", "p"]))
    assert report.well_posed is True
    assert any("closed by a single condition" in note for note in report.notes)


def test_an_interface_couples_the_two_fields_it_names():
    # u is constrained; v is not named by any condition but is joined to u by the interface
    report = analyse(
        _spec(["u", "v"], [_cond("wall", "dirichlet", ["u"]), _cond("join", "interface", ["u", "v"])],
              pde_fields=["u", "v"])
    )
    assert report.well_posed is True


def test_a_declared_field_the_equation_does_not_solve_is_an_output_not_an_unknown():
    # von_mises_2d is the shipped example: vm is post-processed from the displacement
    report = analyse(_spec(["T", "vm"], [_cond("wall", "dirichlet", ["T"])], pde_fields=["T"]))
    assert report.well_posed is True
    assert report.determined == ("T",)
    assert report.derived == ("vm",)
    assert any("output computed from the unknowns" in note for note in report.notes)


def test_the_shipped_von_mises_preset_reports_vm_as_derived():
    report = analyse(get_preset("von_mises_2d"))
    assert report.well_posed is True
    assert report.derived == ("vm",)


def test_a_thermal_condition_naming_the_flux_still_constrains_the_solved_field():
    # a Neumann condition on a thermal case names q_heat / h / T_ref and carries the field in thermal_bc
    condition = _cond("fins", "neumann", ["h", "T_ref"], thermal_bc={"kind": "convection", "T_field": "T"})
    report = analyse(_spec(["T"], [condition]))
    assert report.well_posed is True
    assert report.determined == ("T",)


def test_a_specification_with_no_conditions_is_not_called_under_determined():
    # an integral equation or a surrogate: the equation is the whole specification and there is no
    # boundary to constrain. Reporting every field as free would be this check mistaking a different
    # kind of problem for a bug.
    report = analyse(_spec(["u"], []))
    assert report.well_posed is True
    assert any("no condition at all" in note for note in report.notes)


def test_a_specification_with_no_field_has_nothing_to_determine():
    report = analyse(_spec([], []))
    assert report.well_posed is True
    assert any("no field" in note for note in report.notes)


def test_the_report_describes_itself_both_ways():
    good = analyse(_spec(["T"], [_cond("wall", "dirichlet", ["T"])]))
    assert good.describe().startswith("well posed")
    bad = analyse(_spec(["T"], []))
    assert bad.describe().startswith("well posed")  # no conditions is a note, not a failure
    really_bad = analyse(_spec(["T"], [_cond("wall", "dirichlet", ["other"])]))
    assert really_bad.describe() == "under-determined: T"


# -- the refusal -------------------------------------------------------------
def test_require_identifiable_raises_and_carries_the_report():
    spec = _spec(["T"], [_cond("wall", "dirichlet", ["other"])])
    with pytest.raises(UnderDetermined) as caught:
        require_identifiable(spec)
    assert caught.value.report.undetermined == ("T",)
    assert "constrained by nothing" in str(caught.value)


def test_require_identifiable_returns_the_report_when_the_specification_is_well_posed():
    report = require_identifiable(_spec(["T"], [_cond("wall", "dirichlet", ["T"])]))
    assert isinstance(report, Identifiability)
    assert report.well_posed is True


def test_a_component_reports_whether_it_is_determined():
    assert Component(("T",), ()).determined is False
    assert Component(("T",), ("wall",)).determined is True


# -- the ratchet -------------------------------------------------------------
def test_every_shipped_preset_is_well_posed():
    """The rule is only right if it agrees with the library: a preset that fails here is a rule too strict."""
    failures = {}
    for name in list_presets():
        report = analyse(get_preset(name))
        if not report.well_posed:
            failures[name] = report.undetermined
    assert failures == {}, f"presets reported under-determined: {failures}"


# -- the precondition in pp.solve -------------------------------------------
def _under_determined_spec():
    # T is solved for and the only condition names a field that does not exist
    return _spec(["T"], [_cond("wall", "dirichlet", ["other"])])


def test_the_preflight_refuses_an_under_determined_specification():
    from pinneapple_physics.physical_problem import PhysicalProblem
    from pinneapple_physics.solving import _preflight

    # built directly, so ``validate`` is not in front of it: this is the pass that refuses it
    problem = PhysicalProblem.from_pde_spec(_under_determined_spec())
    with pytest.raises(UnderDetermined):
        _preflight(problem)


def test_the_preflight_accepts_a_well_posed_specification():
    from pinneapple_physics.physical_problem import PhysicalProblem
    from pinneapple_physics.solving import _preflight

    _preflight(PhysicalProblem.from_pde_spec(_spec(["T"], [_cond("wall", "dirichlet", ["T"])])))


def test_solve_runs_the_preflight_and_can_be_asked_to_skip_it(monkeypatch):
    import pinneapple as pp
    from pinneapple_physics import solving

    calls = []
    monkeypatch.setattr(solving, "_preflight", lambda prob: calls.append(prob.name))

    spec = _spec(["T"], [_cond("wall", "dirichlet", ["T"])])
    with pytest.raises(Exception):  # noqa: B017 - the method fails; the preflight is what is being counted
        pp.solve(spec, method="analytic")
    assert calls == ["synthetic"], "the preflight did not run"

    calls.clear()
    with pytest.raises(Exception):  # noqa: B017
        pp.solve(spec, method="analytic", preflight=False)
    assert calls == [], "preflight=False did not skip it"


def test_a_problem_with_no_spec_is_not_refused_by_the_preflight():
    from pinneapple_physics.solving import _preflight

    class NoSpec:
        name = "synthetic"

        def to_pde_spec(self):
            raise AttributeError("no spec here")

    _preflight(NoSpec())  # returns; a problem with no spec has nothing for these passes to read


# -- the namespace -----------------------------------------------------------
def test_the_problem_namespace_reaches_the_analysis():
    import pinneapple as pp

    report = pp.problem.analyse(get_preset("cpu_heatsink_thermal"))
    assert report.well_posed is True
    assert pp.problem.require_identifiable(get_preset("cpu_heatsink_thermal")).well_posed is True
    assert pp.problem.UnderDetermined is UnderDetermined
