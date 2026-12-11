"""The engineering agent (#163): typed tools, a logged run, and a report the trust layer decides.

The tests are written against the acceptance, not the implementation: an intent string runs end to end to a
validated report with every tool call logged, each call goes through a schema, and no sequence of calls — written by
the deterministic planner or proposed by a model — can produce an APPROVED report over a check that failed.

The physics is the wall of ``pinneapple_intent``'s own family, with the numbers the library already measures; nothing
here invents a result.
"""
from __future__ import annotations

import dataclasses
import json
import os

import pytest

from pinneapple_agent import (
    AgentRun,
    EngineeringReport,
    Tool,
    ToolArgumentError,
    ToolSchema,
    engineering_registry,
    read_design,
    required_tools,
    run_agent,
)
from pinneapple_agent.schema import FLAG, NUMBER, Param
from pinneapple_analysis.trust.trust_report import APPROVED, REJECT, REVIEW, SUPPORTS

# The study of the family's own docstring: a 12 mm steel wall, hot inside, air outside.
WALL = "a 12 mm steel wall with k = 200 W/mK, 300 degC inside and air at 25 degC outside with h = 12 W/m2K"
# The same wall in a refractory (k = 0.5), with a design question whose answer is inside the family's range.
REFRACTORY = ("a 12 mm refractory wall, k = 0.5 W/mK, 300 degC inside, air at 25 degC outside, h = 12 W/m2K; how "
              "thin can it be and still keep the cold face at or below 60 degC?")
# A laminar law applied outside its range: the family's own check must reject it.
TURBULENT = "a 20 mm pipe, 3 m long, carrying 5 L/min of water, viscosity 1 mPa*s"
BEAM = "a cantilever beam 0.5 m long with E = 210 GPa carrying 500 N at the tip"


class ScriptedLLM:
    """A planner that answers with a fixed script of steps — the only thing replaced in the model path.

    Everything below it (the toolbox, the schema check, the tools, the trust layer and the report) runs for real, so
    what the test measures is the machinery, not a mock of it.
    """

    def __init__(self, steps: list[dict]):
        self.steps = list(steps)
        self.seen: list[str] = []

    def __call__(self, prompt: str, system: str) -> str:
        self.seen.append(prompt)
        return json.dumps(self.steps.pop(0) if self.steps else {"done": True})


FULL_PLAN = [{"tool": "problem", "args": {}, "why": "read the request"},
             {"tool": "simulate", "args": {}, "why": "solve the ladder"},
             {"tool": "validate", "args": {}, "why": "build the trust report"},
             {"tool": "report", "args": {}, "why": "deliver"}]


# ==================================================================================== the typed tool surface
def test_the_registry_declares_the_six_tools_with_a_schema_each():
    registry = engineering_registry()
    assert registry.names() == ["problem", "simulate", "train", "optimize", "validate", "report"]
    for schema in registry.schemas():
        assert schema["name"] and schema["title"] and schema["summary"]
        assert isinstance(schema["inputs"], dict) and isinstance(schema["returns"], dict)
        assert schema["trust"], "a tool says which layer reads its result"
    optimize = registry.get("optimize").schema
    assert optimize.param("prefer").choices == ("smallest", "largest")
    assert optimize.param("limit_sense").default == "at_most"
    assert optimize.param("lo").unit, "a number argument is given in a stated unit"
    assert set(optimize.json_schema()["properties"]) == {"variable", "limit", "limit_sense", "prefer", "lo", "hi"}


def test_a_call_is_checked_before_it_runs():
    registry = engineering_registry()
    assert registry.check("simulate", {}, ran=("problem",)) is None
    assert registry.check("simulate", {}) == "simulate: it needs ['problem'] first"
    assert "unknown tool" in registry.check("hack", {})
    assert "unknown argument" in registry.check("simulate", {"rung": "analytic"}, ran=("problem",))
    assert "needs ['simulate']" in registry.check("validate", {}, ran=())
    assert registry.check("validate", {}, ran=("problem", "simulate")) is None
    assert "expected a number" in registry.check("optimize", {"limit": "60"}, ran=("simulate",))
    assert "not one of" in registry.check("optimize", {"prefer": "cheapest"}, ran=("simulate",))


def test_a_tool_refuses_its_own_bad_argument_and_says_which_layer_answers_for_it():
    schema = ToolSchema(name="probe", title="probe", summary="a tool for the test",
                        inputs=(Param("n", NUMBER, "a number", unit="m", required=True),
                                Param("flag", FLAG, "a switch")))
    with pytest.raises(ToolArgumentError, match="expected a number"):
        schema.coerce({"n": "1"})
    with pytest.raises(ToolArgumentError, match="n is required"):
        schema.coerce({})
    with pytest.raises(ToolArgumentError, match="unknown argument"):
        schema.coerce({"n": 1, "flag": True, "extra": 0})
    tool = Tool(schema, lambda state, **args: {"measured": args["n"]})       # no decision: not a tool
    with pytest.raises(ValueError, match="declare its decision"):
        tool({}, n=1.0)


# ==================================================================================== end to end
def test_an_intent_string_runs_to_a_validated_report_with_every_call_logged(tmp_path):
    run = run_agent(WALL, out_dir=str(tmp_path))
    assert isinstance(run, AgentRun)
    assert [c.tool for c in run.calls] == ["problem", "simulate", "validate", "report"]
    assert run.decision == APPROVED and run.approved
    report = run.report
    assert report.contract_id and report.family == "heat_wall"
    assert report.qoi["value"] == pytest.approx(572.953, abs=1e-2)
    assert report.qoi["rung"] == "convergence"
    # every call logged with its inputs, its whole output and the decision it declared
    for call in run.calls:
        assert call.decision and isinstance(call.inputs, dict) and isinstance(call.output, dict)
        assert call.seconds >= 0.0
    assert run.calls.of("simulate")[0].decision == APPROVED
    lines = [json.loads(line) for line in open(os.path.join(str(tmp_path), "calls.jsonl"), encoding="utf-8")]
    assert [item["tool"] for item in lines] == ["problem", "simulate", "validate", "report"]
    assert all({"step", "tool", "inputs", "output", "decision"} <= set(item) for item in lines)
    assert all(item["output"]["decision"] == item["decision"] for item in lines)
    markdown = open(os.path.join(str(tmp_path), "report.md"), encoding="utf-8").read()
    assert "**Decision:** APPROVED" in markdown and "572.953" in markdown
    assert report.unsupported == (), "the report quotes only numbers a tool returned"


def test_the_deterministic_run_and_the_model_planned_run_reach_the_same_verdict():
    llm = ScriptedLLM(FULL_PLAN)
    run = run_agent(WALL, llm=llm)
    assert run.planner == "llm-step:custom" and len(llm.seen) >= len(FULL_PLAN)
    assert [c.tool for c in run.calls] == ["problem", "simulate", "validate", "report"]
    plain = run_agent(WALL)
    assert run.decision == plain.decision == APPROVED
    assert run.report.qoi["value"] == pytest.approx(plain.report.qoi["value"])


# ==================================================================================== the trust layer decides
def test_a_model_plan_that_skips_the_validation_cannot_be_approved():
    llm = ScriptedLLM([{"tool": "problem", "args": {}}, {"tool": "simulate", "args": {}}, {"tool": "report", "args": {}}])
    run = run_agent(WALL, llm=llm)
    assert run.decision == REVIEW and not run.approved
    assert any("validate" in blocker for blocker in run.blockers)
    assert run.report.validation is None


def test_a_call_to_a_tool_that_does_not_exist_is_refused_and_recorded():
    llm = ScriptedLLM([{"tool": "hack_the_solver", "args": {"x": 1}}] + FULL_PLAN)
    run = run_agent(WALL, llm=llm)
    refused = run.calls.of("hack_the_solver")
    assert refused and not refused[0].ok and "unknown tool" in refused[0].error
    assert run.decision == REVIEW, "a run with a failed step is never approved"
    assert any("hack_the_solver" in blocker for blocker in run.blockers)


def test_a_study_the_library_rejects_is_rejected_in_the_report():
    run = run_agent(TURBULENT)
    assert run.decision == REJECT and not run.approved
    assert any("laminar" in blocker for blocker in run.blockers)
    failed = [c for c in run.report.checks if c["status"] != SUPPORTS]
    assert failed and any(c["critical"] for c in failed)


def test_the_report_has_no_decision_to_set_and_refuses_a_number_no_tool_returned(tmp_path):
    run = run_agent(WALL, out_dir=str(tmp_path))
    assert "decision" not in EngineeringReport.__dataclass_fields__
    report = run.report
    assert report.decision == report.to_dict()["decision"] == APPROVED
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.decision = APPROVED                                   # type: ignore[misc]
    # a report that quotes a number nothing measured is downgraded, whatever the validation said
    doctored = dataclasses.replace(report, qoi={**report.qoi, "value": 123.456})
    assert "123.456" in doctored.unsupported
    assert doctored.decision == REVIEW and not doctored.approved
    # and one that lost a required call is too
    empty = dataclasses.replace(report, calls=())
    assert empty.decision == REVIEW and any("did not run" in b for b in empty.blockers)


def test_the_validated_report_is_the_library_trust_report():
    run = run_agent(WALL)
    validation = run.report.validation
    assert validation is not None and validation.decisao == APPROVED
    assert validation.cobertura == 1.0 and validation.score == 1.0
    names = {c.name for c in validation.checks}
    assert "cold_face_temperature: the solver against the series-resistance closed form" in names


# ==================================================================================== the optional steps
def test_the_design_question_is_read_from_the_request_and_confirmed_on_the_solver():
    design = read_design(REFRACTORY)
    assert design is not None and design.prefer == "smallest" and design.limit_sense == "at_most"
    assert design.limit == pytest.approx(60.0) and design.limit_unit == "°C"
    assert read_design(WALL) is None, "the plain study asks for no design"
    run = run_agent(REFRACTORY, design="auto")
    assert [c.tool for c in run.calls] == ["problem", "simulate", "optimize", "validate", "report"]
    optimum = next(c for c in run.calls if c.tool == "optimize")
    assert optimum.decision == "confirmed"
    assert optimum.output["variable"] == "thickness"
    assert optimum.output["limit"] == pytest.approx(333.15)          # 60 degC in kelvin
    assert optimum.output["shown"].endswith("mm")
    solved, searched = optimum.output["solver_qoi"], optimum.output["analytic_qoi"]
    assert solved is not None and abs(solved - searched) / searched <= 0.05
    assert optimum.output["meets_limit"] is True
    assert optimum.output["optimum_contract_id"] != run.report.contract_id, "the optimum is its own contract"
    assert run.decision == APPROVED
    assert run.report.unsupported == (), "the wall-clock times the report prints are the ones the log recorded"
    assert any("design" in c["name"].lower() or "optimum" in c["name"].lower() for c in run.report.checks)


def test_a_design_target_the_family_cannot_reach_is_reported_and_blocks_approval():
    # steel conducts 400 times better than the refractory: no wall of the family's range keeps 60 degC
    steel = ("a 12 mm steel wall, k = 200 W/mK, 300 degC inside, air at 25 degC outside, h = 12 W/m2K; how thin can "
             "it be and still keep the cold face at or below 60 degC?")
    run = run_agent(steel, design="auto")
    optimum = next(c for c in run.calls if c.tool == "optimize")
    assert optimum.decision == "unmet" and "solver_qoi" not in optimum.output
    assert optimum.output["reason"] == "does not meet the limit anywhere in the family's range"
    assert run.decision == REVIEW and not run.approved
    assert any("limit" in blocker for blocker in run.blockers)


def test_physics_ai_mode_trains_a_surrogate_and_scores_it_on_held_out_designs():
    run = run_agent(WALL, mode="physics_ai")
    assert [c.tool for c in run.calls] == ["problem", "simulate", "train", "validate", "report"]
    trained = next(c for c in run.calls if c.tool == "train")
    assert trained.decision == "pass"
    assert 0.0 <= trained.output["held_out_relative_error"] <= trained.output["tolerance"]
    assert trained.output["n_designs"] >= 8
    assert run.report.surrogate and run.report.surrogate["ran"]
    assert any(c["name"] == "the surrogate on designs held out of its fit" for c in run.report.checks)
    assert run.decision == APPROVED


# ==================================================================================== the refusals
def test_a_request_that_still_needs_a_value_is_reported_as_unfinished_not_run():
    run = run_agent(BEAM)
    assert [c.tool for c in run.calls] == ["problem", "report"]
    assert run.decision == REVIEW
    assert any("section depth" in blocker for blocker in run.blockers)
    assert run.report.validation is None
    answered = run_agent(BEAM, answers={"height": "20 mm"})
    assert answered.decision == APPROVED and len(answered.calls) == 4


def test_a_request_outside_every_family_is_refused_with_what_it_would_need():
    run = run_agent("write me a poem about the sea")
    problem = next(c for c in run.calls if c.tool == "problem")
    assert problem.decision == "refused"
    assert problem.output["refusal"]["kind"] in ("no_template", "needs")
    assert problem.output["refusal"]["needs"]
    assert run.decision == REVIEW and any("refused" in b for b in run.blockers)


def test_required_tools_follow_the_request():
    assert required_tools("simulation", None) == ("problem", "simulate", "validate", "report")
    assert "train" in required_tools("physics_ai", None)
    assert "optimize" in required_tools("simulation", read_design(REFRACTORY))


# ==================================================================================== the command line
def test_the_command_line_runs_a_study_and_prints_the_report(tmp_path, capsys):
    from pinneapple_agent.cli import main
    assert main([WALL, "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Decision:" in out and "APPROVED" in out
    assert os.path.exists(os.path.join(str(tmp_path), "report.md"))
    assert main([TURBULENT, "--out", str(tmp_path / "t")]) == 2, "a rejected study exits non-zero"
    capsys.readouterr()
    assert main(["--tools"]) == 0
    assert {entry["name"] for entry in json.loads(capsys.readouterr().out)} == set(engineering_registry().names())
