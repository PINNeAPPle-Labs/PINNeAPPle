"""The design-study spec: the frozen schema, the refusals, and a study that runs (#1036, step 1).

The schema is what a Studio wizard and an agent both fill in, so the tests that matter are the ones about its
*shape* (a field cannot be renamed without a failing test) and its *refusals* (a spec that cannot run is refused
before anything is created on disk, with a message naming the field).

The run tests use a toy evaluator whose answer is known: ``cost = (b - 0.03)**2 + 1`` has its minimum at ``b = 0.03``
by inspection, so "the lab found a better design than the baseline" is a statement about the lab, not about a number
recorded from a previous run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pinneapple_autolab.study_spec import (
    IMPLEMENTED_KINDS,
    KINDS,
    SCHEMA_FIELDS,
    SPEC_FORMAT,
    StudySpec,
    ToolEvaluator,
    ToolSimulator,
    run_study,
    tool_from_catalog,
)

BEST_WIDTH = 0.03           # m, where the toy cost bottoms out


def toy_tool(*, b: float, thickness: float) -> dict[str, float]:
    """A tool with a known optimum: cost is minimal at ``b = BEST_WIDTH``, stress falls with width."""
    return {"cost": (b - BEST_WIDTH) ** 2 + 1.0, "stress": 0.05 / b / thickness}


def spec_payload(**overrides) -> dict:
    payload = {
        "format": SPEC_FORMAT,
        "kind": "optimize",
        "title": "narrow the plate",
        "variables": [{"name": "width", "lower": 0.015, "upper": 0.090, "unit": "m"}],
        "evaluator": {
            "tool": "toy",
            "inputs": {"width": "b"},
            "outputs": {"cost": "", "stress": "Pa"},
            "conditions": {"thickness": 0.003},
        },
        "objectives": [{"name": "cost", "sense": "min"}],
        "constraints": [{"name": "stress", "upper": 1.0e3, "unit": "Pa"}],
        "baseline": {"width": 0.060},
        "budget": {"max_runs": 8, "reserve_verify": 2},
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------- the schema
def test_the_schema_fields_are_frozen() -> None:
    """A rename here breaks every spec already written, so it fails a test rather than a user."""
    assert SCHEMA_FIELDS == ("format", "kind", "title", "variables", "evaluator", "objectives", "constraints",
                             "baseline", "budget", "verification")
    assert SPEC_FORMAT == "pinneapple-design-study/v1"


def test_every_kind_the_issue_names_is_accepted_by_the_schema() -> None:
    assert KINDS == ("optimize", "surrogate", "pinn", "inverse", "twin")
    assert IMPLEMENTED_KINDS == ("optimize",)


def test_a_spec_round_trips_through_json_unchanged() -> None:
    spec = StudySpec.from_dict(spec_payload())
    again = StudySpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again.to_dict() == spec.to_dict()


def test_a_document_of_another_version_is_refused_rather_than_guessed() -> None:
    with pytest.raises(ValueError, match="expected a 'pinneapple-design-study/v1' document"):
        StudySpec.from_dict({**spec_payload(), "format": "pinneapple-design-study/v2"})


def test_an_unknown_field_is_refused_so_a_typo_does_not_silently_do_nothing() -> None:
    with pytest.raises(ValueError, match="unknown fields"):
        StudySpec.from_dict({**spec_payload(), "objective": []})


# --------------------------------------------------------------------------- the refusals
def _reasons(**overrides) -> list[str]:
    spec = StudySpec.from_dict(spec_payload(**overrides))
    return spec.validate({"toy": toy_tool})


def test_a_valid_spec_has_no_reason_against_it() -> None:
    assert _reasons() == []


@pytest.mark.parametrize("kind", ["surrogate", "pinn", "inverse", "twin"])
def test_a_kind_the_runner_does_not_implement_is_refused_by_name(kind: str) -> None:
    reasons = _reasons(kind=kind)
    assert any("not implemented" in reason and kind in reason for reason in reasons)


def test_an_unknown_kind_lists_the_ones_that_exist() -> None:
    assert any("is not one of" in reason for reason in _reasons(kind="optimise"))


def test_a_tool_nobody_supplied_is_refused_with_what_was_supplied() -> None:
    spec = StudySpec.from_dict(spec_payload())
    reasons = spec.validate({"other": toy_tool})
    assert any("'toy'" in reason and "other" in reason for reason in reasons)


def test_an_objective_on_an_output_the_tool_does_not_produce_is_refused() -> None:
    reasons = _reasons(objectives=[{"name": "livetime", "sense": "max"}])
    assert any("'livetime'" in reason and "cost" in reason for reason in reasons)


def test_a_constraint_on_an_output_the_tool_does_not_produce_is_refused() -> None:
    reasons = _reasons(constraints=[{"name": "buckling", "upper": 1.0}])
    assert any("'buckling'" in reason for reason in reasons)


def test_a_variable_that_never_reaches_the_tool_is_refused() -> None:
    reasons = _reasons(variables=[{"name": "width", "lower": 0.015, "upper": 0.09},
                                  {"name": "angle", "lower": 0.0, "upper": 1.0}],
                       baseline={"width": 0.06, "angle": 0.5})
    assert any("'angle'" in reason and "never reach" in reason for reason in reasons)


def test_a_mapping_to_something_that_is_not_a_variable_is_refused() -> None:
    payload = spec_payload()
    payload["evaluator"] = {**payload["evaluator"], "inputs": {"width": "b", "spare": "c"}}
    assert any("'spare'" in reason for reason in StudySpec.from_dict(payload).validate({"toy": toy_tool}))


def test_a_repeated_variable_is_refused() -> None:
    reasons = _reasons(variables=[{"name": "width", "lower": 0.015, "upper": 0.09},
                                  {"name": "width", "lower": 0.02, "upper": 0.08}])
    assert any("repeats" in reason for reason in reasons)


def test_an_empty_title_is_refused() -> None:
    assert any("title is empty" in reason for reason in _reasons(title="  "))


def test_a_budget_that_cannot_pay_for_a_baseline_and_a_verification_is_refused() -> None:
    """``Budget`` refuses at construction, so a spec with an unpayable budget never exists to be validated."""
    with pytest.raises(ValueError, match="at least 2 simulations"):
        StudySpec.from_dict(spec_payload(budget={"max_runs": 1, "reserve_verify": 0}))


def test_a_baseline_that_does_not_name_the_variables_is_refused() -> None:
    assert any("baseline does not name" in reason for reason in _reasons(baseline={}))


def test_a_baseline_outside_the_design_space_is_refused() -> None:
    assert any("outside" in reason for reason in _reasons(baseline={"width": 0.5}))


def test_a_limit_relative_to_a_baseline_value_nobody_measured_is_refused() -> None:
    reasons = _reasons(constraints=[{"name": "stress", "upper_frac_of_baseline": 1.0}])
    assert any("relative to the baseline" in reason for reason in reasons)


def test_the_spec_refuses_to_run_and_creates_nothing(tmp_path: Path) -> None:
    spec = StudySpec.from_dict(spec_payload(kind="pinn"))
    target = tmp_path / "study"
    with pytest.raises(ValueError, match="the study cannot run"):
        run_study(spec, target, tools={"toy": toy_tool})
    assert not target.exists(), "a refused spec created its output directory"


# --------------------------------------------------------------------------- the adapter
def test_the_adapter_maps_variables_to_the_tool_keywords_and_keeps_the_conditions() -> None:
    spec = StudySpec.from_dict(spec_payload())
    simulator = ToolSimulator(spec.evaluator, toy_tool)
    assert simulator.kwargs({"width": 0.05}) == {"thickness": 0.003, "b": 0.05}


def test_the_adapter_reads_only_the_outputs_the_evaluator_names() -> None:
    evaluator = ToolEvaluator(tool="toy", inputs={"width": "b"}, outputs={"cost": ""},
                              conditions={"thickness": 0.003})
    outcome = ToolSimulator(evaluator, toy_tool).run({"width": 0.05}, "unused")
    assert outcome.ok and set(outcome.outputs) == {"cost"}


def test_a_tool_that_raises_is_a_failed_run_not_a_result() -> None:
    def broken(**_):
        raise RuntimeError("the solver did not converge")

    spec = StudySpec.from_dict(spec_payload())
    outcome = ToolSimulator(spec.evaluator, broken).run({"width": 0.05}, "unused")
    assert not outcome.ok and "did not converge" in outcome.message


def test_a_tool_that_forgets_an_output_is_a_failed_run_naming_it() -> None:
    def partial(**_):
        return {"cost": 1.0}

    spec = StudySpec.from_dict(spec_payload())
    outcome = ToolSimulator(spec.evaluator, partial).run({"width": 0.05}, "unused")
    assert not outcome.ok and "stress" in outcome.message


def test_a_missing_variable_is_reported_by_the_adapter() -> None:
    spec = StudySpec.from_dict(spec_payload())
    assert ToolSimulator(spec.evaluator, toy_tool).check({}) == ["design does not set 'width'"]


def test_a_tool_id_resolves_to_the_callable_the_studio_calls() -> None:
    """``"<module>:<symbol>"`` is the id form the Studio uses; the resolver imports that symbol."""
    resolved = tool_from_catalog("pinneapple_autolab.mission:Mission")
    assert resolved.__name__ == "Mission"


def test_a_tool_id_without_a_symbol_is_refused() -> None:
    with pytest.raises(ValueError, match="<module>:<symbol>"):
        tool_from_catalog("pinneapple_autolab.mission")


# --------------------------------------------------------------------------- the run
def test_a_study_runs_within_its_budget_and_writes_its_summary(tmp_path: Path) -> None:
    """The budget is a hard count: the lab may use fewer runs than asked, never more."""
    spec = StudySpec.from_dict(spec_payload(budget={"max_runs": 8, "reserve_verify": 2}))
    summary = run_study(spec, tmp_path, tools={"toy": toy_tool})
    assert summary["budget"]["used_runs"] <= 8
    assert "spec" in summary and summary["spec"]["kind"] == "optimize"
    written = json.loads((tmp_path / "study.json").read_text(encoding="utf-8"))
    assert written["spec"] == spec.to_dict()
    assert written["budget"]["used_runs"] <= 8


def test_the_study_improves_on_the_baseline_where_the_answer_is_known(tmp_path: Path) -> None:
    """The toy cost bottoms out at ``b = BEST_WIDTH``, and the baseline is twice as far from it.

    The assertion is on the *cost the tool returns for the design the lab picked*, evaluated here, against the cost
    of the baseline -- both from the same function, so a change in the lab that stops improving is visible.
    """
    spec = StudySpec.from_dict(spec_payload(budget={"max_runs": 10, "reserve_verify": 2}))
    summary = run_study(spec, tmp_path, tools={"toy": toy_tool})
    best = summary.get("best")
    assert best is not None, "the lab returned no simulated design"
    design = dict(best.get("params") or best.get("x") or {})
    assert design, f"the best design carries no parameters: {sorted(best)}"
    best_cost = toy_tool(b=design["width"], thickness=0.003)["cost"]
    baseline_cost = toy_tool(b=0.060, thickness=0.003)["cost"]
    assert best_cost < baseline_cost, f"the lab's design costs {best_cost:.4g}, the baseline {baseline_cost:.4g}"


def test_the_study_records_the_spec_that_produced_it(tmp_path: Path) -> None:
    spec = StudySpec.from_dict(spec_payload())
    summary = run_study(spec, tmp_path, tools={"toy": toy_tool})
    assert summary["out_dir"] == str(tmp_path)
    assert summary["spec"]["evaluator"]["tool"] == "toy"


# --------------------------------------------------------------------------- the flow node
def test_the_flow_node_runs_a_study_and_flattens_the_best_design(tmp_path: Path) -> None:
    """The Studio's door is the node: the whole document in one parameter, the numbers out as ports."""
    # Importing the node module registers only this node; ``pinneapple_flow.nodes_ext`` imports every package and
    # costs minutes, which a unit test should not pay.
    import pinneapple_flow.nodes_ext.design_study as node_module
    from pinneapple_flow.registry import REGISTRY

    spec = REGISTRY.get("design.study")
    assert spec is not None and spec.fn is node_module.design_study
    out = spec.fn({}, {}, {"spec": spec_payload(budget={"max_runs": 8, "reserve_verify": 2}),
                           "tools": {"toy": toy_tool}, "n_doe": 0, "out_dir": str(tmp_path)})

    metrics = out["metrics"]
    assert metrics["runs_used"] <= 8 and metrics["runs_allowed"] == 8
    assert metrics["failed_runs"] == 0
    assert "best.width" in metrics and "best.cost" in metrics
    assert out["report"]["spec"]["title"] == "narrow the plate"
