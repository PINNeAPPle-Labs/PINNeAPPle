"""The structured engineering problem (#1842): the versioned schema, the citations, the conflicts and the trace.

The tests are written against the promise, not the implementation: a requirement keeps the page and the words it was
read from, a bound with no unit is refused instead of filed, two bounds that cannot both hold are reported with both
numbers, a trace points at a metric somebody actually computed and a file somebody actually wrote, and the chain
reads in both directions -- requirement to artifact, artifact to requirement -- through the same records.
"""
from __future__ import annotations

import json

import pytest
import yaml

import pinneapple_intent as I
from pinneapple_intent.engineering import (
    CONFLICT_BOUNDS,
    CONFLICT_TRACE_UNITS,
    CONFLICT_UNITS,
    SCHEMA_ID,
    SCHEMA_VERSION,
    Bound,
    Citation,
    EngineeringProblem,
    Metric,
    Requirement,
    Simulation,
    Trace,
)
from pinneapple_problemdesign.schema import Assumption, ProblemSpec

WALL = "a 12 mm steel wall with k = 200 W/mK, 300 degC inside and air at 25 degC outside with h = 12 W/m2K"


# ===================================================================================== the schema and its version
def test_the_document_says_which_schema_and_which_version_it_is():
    problem = EngineeringProblem(title="Forno TL1")
    doc = problem.to_dict()
    assert doc["schema"] == SCHEMA_ID == "pinneapple.engineering"
    assert doc["schema_version"] == SCHEMA_VERSION == 1
    assert EngineeringProblem.from_dict(doc).title == "Forno TL1"


def test_the_document_round_trips_through_json_and_yaml_with_the_same_id(tmp_path):
    problem = _worked_example()
    from_json = EngineeringProblem.from_dict(json.loads(problem.to_json()))
    from_yaml = EngineeringProblem.from_dict(yaml.safe_load(problem.to_yaml()))
    assert from_json.to_dict() == problem.to_dict() == from_yaml.to_dict()
    assert from_json.id == problem.id == from_yaml.id
    for suffix in (".json", ".yaml"):
        path = problem.write(str(tmp_path / f"problem{suffix}"))
        assert EngineeringProblem.read(path).id == problem.id


def test_a_document_from_a_newer_version_is_refused_with_the_versions_this_library_reads():
    with pytest.raises(ValueError, match=r"schema_version 2 is not one this library reads.*\[0, 1\]"):
        EngineeringProblem.migrate({"schema": SCHEMA_ID, "schema_version": 2})
    with pytest.raises(ValueError, match="not a pinneapple.engineering document"):
        EngineeringProblem.migrate({"schema": "something-else"})


def test_a_version_0_draft_migrates_to_unresolved_requirements_and_invents_no_bound():
    draft = {
        "schema": SCHEMA_ID, "schema_version": 0, "title": "draft from a meeting",
        "requirements": ["the cold face stays below 90 degC", "the unit runs quiet"],
        "physics": {"equations": ["d/dx (k dT/dx) = 0"], "assumptions": ["steady state"]},
    }
    problem = EngineeringProblem.migrate(draft)
    assert [r.status for r in problem.requirements] == ["unresolved", "unresolved"]
    assert [r.text for r in problem.requirements] == draft["requirements"]
    assert all(r.relation == "none" and r.limit is None for r in problem.requirements)
    assert problem.equations == ["d/dx (k dT/dx) = 0"]
    assert problem.migrations == ["v0 -> v1: 2 free-text requirement(s) migrated with status 'unresolved'; "
                                  "no bound was invented"]
    # the migrated document is a v1 document and reads back unchanged
    assert problem.to_dict()["schema_version"] == 1
    assert EngineeringProblem.from_dict(problem.to_dict()).to_dict() == problem.to_dict()


def test_the_elicitation_draft_walks_the_same_migration_path():
    spec = ProblemSpec(title="Forno", goal="prever a face fria")
    spec.physics.governing_equations = ["d/dx (k dT/dx) = 0"]
    spec.physics.constraints = ["the cold face stays below 90 degC", "no radiation"]
    spec.physics.boundary_conditions = ["T = 300 degC on the hot face"]
    spec.assumptions = [Assumption("steady state", confidence=0.7)]
    problem = EngineeringProblem.from_problem_spec(spec)
    assert [r.requirement_id for r in problem.requirements] == ["CON-001", "CON-002"]
    assert {r.status for r in problem.requirements} == {"unresolved"}
    assert [r.kind for r in problem.requirements] == ["constraint", "constraint"]
    assert problem.assumptions[0].text == "steady state" and problem.assumptions[0].confidence == 0.7
    assert problem.conditions[0].describe() == "boundary @ boundary 1: T = 300 degC on the hot face"
    assert problem.migrations and "v0 -> v1" in problem.migrations[0]


# ===================================================================================== requirements and citations
def test_a_requirement_keeps_the_page_and_the_words_it_was_read_from():
    problem = EngineeringProblem.from_text(
        'REQ-004  max  cold_face_temperature  90 degC  [§4.2, p. 7]  '
        '"the cold face shall stay below 90 degC"',
        document="Forno TL1 - requisitos", retrieved="2026-12-09")
    requirement = problem.requirement("REQ-004")
    assert requirement.status == "stated" and requirement.relation == "max"
    assert requirement.limit == Bound(90.0, "degC")
    assert requirement.limit.si == pytest.approx(363.15)          # the same number in base units
    citation = requirement.citations[0]
    assert citation.document == "Forno TL1 - requisitos"
    assert citation.locator == "§4.2, p. 7"
    assert citation.quote == "the cold face shall stay below 90 degC"
    assert citation.retrieved == "2026-12-09" and len(citation.sha256) == 32


def test_the_text_reader_parses_the_documented_forms_and_says_what_it_could_not_parse():
    problem = EngineeringProblem.from_text("""
        # a comment is skipped
        REQ-001  max  cold_face_temperature  90 degC  [§4.2]
        REQ-002  >=   wall_thickness  12 mm
        REQ-003  between  wall_thickness  12 mm and 20 mm  [§2.2]
        REQ-004  equals  material  carbon steel
        REQ-005  the unit shall be quieter than the previous one  [§5]
    """, document="spec")
    assert problem.requirement("REQ-001").relation == "max"
    assert problem.requirement("REQ-002").relation == "min"
    assert problem.requirement("REQ-003").relation == "between"
    assert problem.requirement("REQ-003").upper.display() == "20 mm"
    # a word cannot be bounded: the line is kept, unresolved, with the reason, instead of being dropped
    assert problem.requirement("REQ-004").status == "unresolved"
    assert problem.requirement("REQ-005").status == "unresolved"
    assert problem.requirement("REQ-005").text.startswith("REQ-005  the unit shall be quieter")
    assert len(problem.notes) == 2
    assert problem.notes[0].startswith("line 6: not parsed into a bound (no number in 'material")
    assert problem.notes[1].startswith("line 7: not parsed into a bound")
    assert [r.requirement_id for r in problem.unresolved()] == ["REQ-004", "REQ-005"]


def test_a_number_without_a_unit_is_refused_at_the_bound_and_never_filed():
    with pytest.raises(ValueError, match="has no unit: a number without one cannot be checked"):
        Bound(90.0, "")
    with pytest.raises(ValueError, match="unknown unit 'furlong'"):
        Bound(90.0, "kg/furlong")
    problem = EngineeringProblem.from_text("REQ-009  max  cold_face_temperature  90  [§4]", document="spec")
    assert problem.requirement("REQ-009").status == "unresolved"
    assert "has no unit" in problem.requirement("REQ-009").question


def test_an_unresolved_requirement_may_not_carry_a_bound():
    with pytest.raises(ValueError, match="an unresolved requirement carries no bound"):
        Requirement("REQ-001", "face below 90 degC", name="cold_face_temperature", relation="max",
                    limit=Bound(90, "degC"), status="unresolved")


# ===================================================================================== conflicts
def test_contradictory_constraints_are_reported_with_both_sides_and_both_numbers():
    problem = EngineeringProblem(title="conflicting spec").with_requirement(
        Requirement("REQ-001", "the cold face stays below 90 degC", name="cold_face_temperature",
                    relation="max", limit=Bound(90, "degC"))).with_requirement(
        Requirement("REQ-002", "the cold face must stay above 120 degC to avoid condensation",
                    name="cold face temperature", relation="min", limit=Bound(120, "degC")))
    conflicts = problem.conflicts()
    assert len(conflicts) == 1 and conflicts[0].kind == CONFLICT_BOUNDS
    assert {conflicts[0].left, conflicts[0].right} == {"REQ-001", "REQ-002"}
    message = conflicts[0].message
    assert "REQ-001 requires cold_face_temperature <= 90 degC" in message
    assert "REQ-002 requires cold face temperature >= 120 degC" in message
    assert "at least 120 degC" in message and "at most 90 degC" in message
    assert "30 degC apart" in message                     # the two numbers, and the gap between them
    assert problem.status == "conflicted" and problem.coverage()["conflicts"] == 1


def test_the_same_bound_in_the_same_direction_is_a_refinement_not_a_contradiction():
    problem = EngineeringProblem(title="tighter is not a conflict").with_requirement(
        Requirement("REQ-001", "below 90 degC", name="cold_face_temperature", relation="max",
                    limit=Bound(90, "degC"))).with_requirement(
        Requirement("REQ-002", "below 65 degC", name="cold_face_temperature", relation="max",
                    limit=Bound(65, "degC")))
    assert problem.conflicts() == []
    assert problem.requirement("REQ-002").accepted(335.0) is True        # 61.85 degC: inside the tighter bound
    assert problem.requirement("REQ-002").accepted(340.0) is False       # 66.85 degC: outside it
    assert problem.requirement("REQ-001").accepted(340.0) is True        # ... and inside the looser one


def test_a_between_whose_lower_bound_is_above_its_upper_bound_is_a_conflict_on_its_own():
    problem = EngineeringProblem(title="empty interval").with_requirement(
        Requirement("REQ-005", "the thickness shall be between 10 and 2 mm", name="wall_thickness",
                    relation="between", limit=Bound(10, "mm"), upper=Bound(2, "mm")))
    (conflict,) = problem.conflicts()
    assert conflict.kind == CONFLICT_BOUNDS and conflict.left == conflict.right == "REQ-005"
    assert "wall_thickness between 10 mm and 2 mm" in conflict.message
    assert "8 mm above the upper bound" in conflict.message


def test_a_between_against_a_min_that_escapes_it_is_a_conflict():
    problem = EngineeringProblem(title="t").with_requirement(
        Requirement("REQ-001", "between", name="wall_thickness", relation="between",
                    limit=Bound(12, "mm"), upper=Bound(20, "mm"))).with_requirement(
        Requirement("REQ-002", "at least 25 mm", name="wall_thickness", relation="min", limit=Bound(25, "mm")))
    (conflict,) = problem.conflicts()
    assert conflict.kind == CONFLICT_BOUNDS and "5 mm apart" in conflict.message


def test_one_quantity_bounded_in_two_dimensions_is_reported_as_a_unit_mismatch():
    problem = EngineeringProblem(title="unit mismatch").with_requirement(
        Requirement("REQ-003", "at least 12 mm of wall", name="wall_thickness", relation="min",
                    limit=Bound(12, "mm"))).with_requirement(
        Requirement("REQ-004", "no more than 3 kg/s through the wall", name="wall thickness", relation="max",
                    limit=Bound(3, "kg/s")))
    (conflict,) = problem.conflicts()
    assert conflict.kind == CONFLICT_UNITS and {conflict.left, conflict.right} == {"REQ-003", "REQ-004"}
    assert "12 mm (m)" in conflict.message and "3 kg/s (kg·s^-1)" in conflict.message


def test_a_metric_offered_as_evidence_in_the_wrong_dimension_is_a_conflict_not_a_pass():
    problem = _problem_with_simulation().with_requirement(
        Requirement("REQ-001", "face below 90 degC", name="cold_face_temperature", relation="max",
                    limit=Bound(90, "degC")))
    problem = problem.with_trace(Trace("REQ-001", "SIM-heat_wall", "thermal_resistance", "report"))
    (conflict,) = problem.conflicts()
    assert conflict.kind == CONFLICT_TRACE_UNITS
    assert "measures thermal_resistance as 0.0833933 m2*K/W (kg^-1·s^3·K)" in conflict.message
    assert "bounds cold_face_temperature <= 90 degC (K)" in conflict.message
    evidence = problem.evidence_for("REQ-001")[0]
    assert evidence.satisfied is None and "not comparable" in evidence.message


# ===================================================================================== traceability
def test_a_requirement_traces_to_its_simulation_metric_and_artifact_and_the_numbers_are_judged():
    problem = _worked_example()
    (evidence,) = problem.evidence_for("REQ-001")
    assert evidence.trace.simulation == "SIM-heat_wall"
    assert evidence.metric.name == "cold_face_temperature"
    assert evidence.metric.si == pytest.approx(572.953, rel=1e-4)        # the convergence rung, in K
    assert evidence.metric.source == "convergence"
    assert evidence.satisfied is False
    assert "REQ-001 requires cold_face_temperature <= 90 degC" in evidence.message
    assert "572.953 K" in evidence.message and "209.803 K above the upper bound" in evidence.message


def test_an_artifact_names_the_requirements_it_claims_to_satisfy():
    problem = _worked_example()
    artifacts = problem.artifacts_for("REQ-001")
    assert len(artifacts) == 1 and artifacts[0].endswith("report.md")
    backwards = problem.requirements_for_artifact("report")
    assert [r.requirement_id for r in backwards] == ["REQ-001"]
    assert problem.requirements_for_artifact("trust") == []
    # and from the simulation: which requirements does this run answer?
    assert [r.requirement_id for r in problem.requirements_for_simulation("SIM-heat_wall")] == ["REQ-001"]


def test_a_satisfied_requirement_says_so():
    problem = _worked_example(limit_degC=1100.0)
    (evidence,) = problem.evidence_for("REQ-001")
    assert evidence.satisfied is True and "satisfied" in evidence.message.split(":")[-1]


def test_the_coverage_says_what_is_evidenced_uncovered_and_contradicted():
    problem = _worked_example().with_requirement(
        Requirement("REQ-002", "at least 8 mm of wall", name="wall_thickness", relation="min",
                    limit=Bound(8, "mm")))
    coverage = problem.coverage()
    assert coverage["requirements"] == 2 and coverage["evidenced"] == 1
    assert coverage["uncovered"] == ["REQ-002"] and coverage["contradicted"] == ["REQ-001"]
    assert coverage["uncited"] == 1                                  # REQ-002 was never given a page
    assert problem.status == "partially evidenced"


def test_a_trace_that_points_at_nothing_that_exists_is_refused_when_the_document_is_built():
    base = _problem_with_simulation()
    with pytest.raises(ValueError, match="trace points at requirement 'REQ-404'"):
        EngineeringProblem(title="x", requirements=[], simulations=base.simulations,
                           traces=[Trace("REQ-404", "SIM-heat_wall", "cold_face_temperature", "report")])
    with pytest.raises(ValueError, match="names metric 'nobody_computed'"):
        EngineeringProblem(title="x", requirements=[_req()], simulations=base.simulations,
                           traces=[Trace("REQ-001", "SIM-heat_wall", "nobody_computed", "report")])
    with pytest.raises(ValueError, match="names artifact 'nofile'"):
        EngineeringProblem(title="x", requirements=[_req()], simulations=base.simulations,
                           traces=[Trace("REQ-001", "SIM-heat_wall", "cold_face_temperature", "nofile")])


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError, match="duplicate requirement id 'REQ-001'"):
        EngineeringProblem(title="x", requirements=[_req(), _req()])


def test_a_fidelity_level_that_no_rung_runs_is_refused():
    from pinneapple_intent.contract import Rung
    with pytest.raises(ValueError, match="fidelity level 'wishful_thinking' is not one of the rungs"):
        EngineeringProblem(title="x", fidelity=[Rung("wishful_thinking", "", "")])


# ===================================================================================== what it reuses
def test_a_study_run_enters_as_a_simulation_without_copying_its_numbers():
    contract = I.compile_study(WALL)
    run = I.run_study(contract)
    simulation = Simulation.from_run(run)
    assert simulation.contract_id == contract.id
    assert simulation.rungs == ("analytic", "numerical", "convergence")
    assert simulation.artifacts == run.files and simulation.decision == run.decision
    assert simulation.metric("cold_face_temperature").unit == "K"
    assert simulation.metric("cold_face_temperature").value == pytest.approx(run.qoi)
    # a metric comes from the most reliable rung that reported it, the rule StudyRun.qoi already uses
    assert simulation.metric("cold_face_temperature").source == "convergence"


def test_a_contract_gives_the_physics_side_with_the_family_s_own_equations_and_ladder():
    contract = I.compile_study(WALL)
    problem = EngineeringProblem.from_study_contract(contract)
    assert problem.equations == list(contract.equations)
    assert [s.text for s in problem.assumptions] == list(contract.assumptions)
    assert [r.name for r in problem.fidelity] == list(contract.rung_names)
    assert problem.goal == contract.objective
    assert any(contract.id in note for note in problem.notes)


def test_a_contract_with_open_questions_gives_unresolved_requirements():
    contract = I.compile_study("a cantilever beam 0.5 m long with E = 210 GPa carrying 500 N at the tip")
    assert contract.status == I.NEEDS_CLARIFICATION
    problem = EngineeringProblem.from_study_contract(contract)
    assert [r.requirement_id for r in problem.requirements] == ["REQ-height"]
    assert problem.requirements[0].status == "unresolved"
    assert problem.requirements[0].question == contract.questions[0].text


def test_a_veriphysics_case_enters_as_the_validation_side_of_a_simulation():
    from pinneapple_veriphysics.usecase import PROFILE_PRESETS
    from pinneapple_veriphysics.validation_case import (
        CheckVerdict,
        ModelVersion,
        ProblemRef,
        ReferenceComparison,
        ValidationCase,
    )
    profile = PROFILE_PRESETS["industrial_screening"].with_changes(target_error_pct=5.0)
    case = ValidationCase.open(profile=profile, model=ModelVersion("pinn_heat2d", "v3", checkpoint_sha256="a" * 64),
                               problem=ProblemRef("steady heat 2-D", pde="poisson"),
                               requested_use="screening at 95 C", actor="analyst")
    case = case.with_checks([CheckVerdict("PDE residual", "verification", True, 3e-3, 1e-2)])
    case = case.with_reference(ReferenceComparison("ref01", "analytic solution", "T at the wall", 1.2,
                                                   source="exact solution"))
    simulation = Simulation.from_case(case)
    assert simulation.simulation_id == case.case_id and simulation.case_ids == (case.case_id,)
    assert simulation.metrics["PDE residual"].passed is True and simulation.metrics["PDE residual"].value is None
    assert simulation.metrics["ref01.error"].value == pytest.approx(1.2)
    assert simulation.metrics["ref01.error"].unit == "%"
    assert simulation.metrics["ref01.error"].passed is True           # 1.2 % inside the profile's 5 %
    problem = EngineeringProblem(title="case as evidence", simulations=[simulation])
    assert problem.validate() == []


# ===================================================================================== the report
def test_the_report_lists_each_requirement_with_its_evidence_and_reads_backward_from_the_artifact():
    report = _worked_example().report()
    assert "| REQ-001 | stated | performance | cold_face_temperature <= 90 degC |" in report
    assert "Forno TL1 spec, §4.2, p. 7: 'the cold face shall stay below 90 degC'" in report
    assert "cold_face_temperature = 572.953 K (not satisfied)" in report
    assert "## Artifact -> requirements" in report and "| report |" in report
    assert "1 requirements, 1 evidenced" in report.replace("**", "")


# ===================================================================================== fixtures of this module
def _req(requirement_id: str = "REQ-001") -> Requirement:
    return Requirement(requirement_id, "the cold face stays below 90 degC", name="cold_face_temperature",
                       relation="max", limit=Bound(90, "degC"))


def _problem_with_simulation() -> EngineeringProblem:
    """A document whose only simulation is the heat-wall run, built once: the run costs a solver call."""
    global _CACHED
    try:
        return _CACHED
    except NameError:
        pass
    import tempfile

    contract = I.compile_study(WALL)
    # ``out_dir`` makes the run write contract.json, run.json, report.md and trust.md: those files are the artifacts
    # a trace can point at, and a run nobody wrote has none
    run = I.run_study(contract, out_dir=tempfile.mkdtemp(prefix="engineering-schema-"))
    _CACHED = EngineeringProblem(title="cached", simulations=[Simulation.from_run(run)])
    return _CACHED


def _worked_example(limit_degC: float = 90.0) -> EngineeringProblem:
    """The example the guide documents: two requirements, one run, one trace, one citation."""
    problem = _problem_with_simulation()
    problem = problem.with_requirement(
        Requirement("REQ-001", "the cold face shall stay below 90 degC", name="cold_face_temperature",
                    relation="max", limit=Bound(limit_degC, "degC"),
                    citations=(Citation("Forno TL1 spec", "§4.2, p. 7",
                                        "the cold face shall stay below 90 degC", "2026-12-09"),)))
    return problem.with_trace(Trace("REQ-001", "SIM-heat_wall", "cold_face_temperature", "report"))


# ===================================================================================== metrics and units
def test_a_metric_without_a_unit_is_refused_because_it_cannot_evidence_anything():
    with pytest.raises(ValueError, match="a value with no unit cannot be traced"):
        Metric("cold_face_temperature", 572.9, "")
    metric = Metric("cold_face_temperature", 572.953, "K")
    assert metric.dim == Bound(1.0, "K").dim and metric.si == pytest.approx(572.953)


def test_a_bound_converts_with_the_library_unit_parser():
    assert Bound(12, "mm").si == pytest.approx(0.012)
    assert Bound(90, "degC").si == pytest.approx(363.15)
    assert Bound(90, "degC").dim == Bound(300, "K").dim
    assert Bound("carbon steel", "").is_choice and Bound("carbon steel", "").si is None
