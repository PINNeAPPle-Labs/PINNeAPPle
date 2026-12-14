"""The generative CAD engine: the model proposes, the IR refuses, the kernel builds, the gate decides.

Three things are measured here rather than trusted:

* the numbers -- a tube's volume and a plate-with-holes volume are compared with the closed-form value, a STEP is
  exported, imported back and measured again;
* the refusals -- an operation outside the catalogue, an argument the operation does not take, a dimension naming
  a parameter nobody declared, a pipe whose wall has no thickness, a constraint over a measurement no build
  reports, a component pair occupying the same space, a constraint the finished part violates;
* the loop -- a refused answer goes back to the model and the repaired one is what gets built, the attempts are
  kept, and the variants never call the model again.

No network and no model: the exchange is a function, which is exactly the seam :class:`pinneapple_llm.LLMAssist`
exists for.
"""
from __future__ import annotations

import json
import math
import sys
import types

import pytest

from pinneapple_design.generative import (
    GeometrySpec,
    SpecError,
    compile_spec,
    export_build,
    generate_part,
    geometry_gate,
    sample_variants,
)
from pinneapple_llm import LLMAssist

cq = pytest.importorskip("cadquery", reason='the generative CAD kernel needs cadquery: pip install "pinneapple[cad]"')

TUBE = {
    "parameters": {"od": {"value": 60, "unit": "mm"}, "id": {"value": 50}, "length": {"value": 200}},
    "part": {"op": "tube", "outer_diameter": "od", "inner_diameter": "id", "height": "length"},
    "constraints": ["bbox_z <= 250"],
}


def scripted(*answers):
    """An LLM whose replies are given in order, recording every prompt it was asked."""
    prompts: list[str] = []
    queue = list(answers)

    def call(prompt: str, system: str) -> str:
        prompts.append(prompt)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        return answer if isinstance(answer, str) else json.dumps(answer)

    llm = LLMAssist(call=call)
    llm.prompts = prompts
    return llm


# --------------------------------------------------------------------------- the IR: what may be said
def test_an_operation_outside_the_catalogue_is_refused_by_name():
    with pytest.raises(SpecError, match="sweep_along_path"):
        GeometrySpec.from_dict({"part": {"op": "sweep_along_path", "path": []}})


def test_an_argument_the_operation_does_not_take_is_refused():
    with pytest.raises(SpecError, match="does not take"):
        GeometrySpec.from_dict({"part": {"op": "sphere", "diameter": 10, "radius": 5}})


def test_a_dimension_naming_an_undeclared_parameter_is_refused_with_the_declared_names():
    with pytest.raises(SpecError) as caught:
        GeometrySpec.from_dict({
            "parameters": {"od": 60},
            "part": {"op": "cylinder", "diameter": "od", "height": "length"},
        })
    assert "'length' is not a declared parameter" in str(caught.value)
    assert "['od']" in str(caught.value)


def test_a_pipe_whose_inner_diameter_is_not_smaller_is_refused_before_the_kernel_sees_it():
    with pytest.raises(SpecError, match="wall has no thickness"):
        GeometrySpec.from_dict({
            "part": {"op": "tube", "outer_diameter": 60, "inner_diameter": 60, "height": 100},
        })


def test_a_constraint_over_a_measurement_no_build_reports_is_refused():
    with pytest.raises(SpecError, match="mass_kg"):
        GeometrySpec.from_dict({"part": {"op": "sphere", "diameter": 10}, "constraints": ["mass_kg < 5"]})


def test_every_problem_is_reported_in_one_refusal():
    with pytest.raises(SpecError) as caught:
        GeometrySpec.from_dict({
            "parameters": {"od": "sixty"},
            "part": {"op": "sphere", "diameter": 10},
            "constraints": ["not a comparison"],
        })
    assert len(caught.value.problems) >= 2, caught.value.problems


def test_a_component_name_that_is_not_an_identifier_is_refused():
    with pytest.raises(SpecError, match="plain identifier"):
        GeometrySpec.from_dict({"components": {"shell body": {"op": "sphere", "diameter": 10}}})


# --------------------------------------------------------------------------- build and measure
def test_a_tube_builds_and_measures_the_closed_form_volume():
    build = compile_spec(GeometrySpec.from_dict(TUBE))
    analytic = math.pi * (30.0 ** 2 - 25.0 ** 2) * 200.0
    assert build.measurements["volume"] == pytest.approx(analytic, rel=1e-6)
    assert (build.measurements["bbox_x"], build.measurements["bbox_z"]) == pytest.approx((60.0, 200.0))
    assert build.measurements["n_solids"] == 1


def test_a_plate_with_a_pattern_of_holes_measures_what_the_holes_remove():
    spec = GeometrySpec.from_dict({
        "parameters": {"w": 120, "d": 80, "t": 10, "dh": 8, "n": 3, "pitch": 25},
        "part": {"op": "cut", "parts": [
            {"op": "box", "length": "w", "width": "d", "height": "t"},
            {"op": "linear_pattern", "direction": "x", "count": "n", "spacing": "pitch",
             "part": {"op": "cylinder", "diameter": "dh", "height": 20}},
        ]},
    })
    build = compile_spec(spec)
    # the cylinders stand on z = 0 and the box is centred on the origin, so each hole removes half its height
    removed = 3 * math.pi * (8 / 2) ** 2 * (10 / 2)
    assert build.measurements["volume"] == pytest.approx(120 * 80 * 10 - removed, rel=1e-3)


def test_a_circular_pattern_places_copies_on_the_pitch_circle():
    spec = GeometrySpec.from_dict({
        "part": {"op": "circular_pattern", "count": 6, "radius": 40,
                 "part": {"op": "cylinder", "diameter": 10, "height": 12}},
    })
    build = compile_spec(spec)
    assert build.measurements["n_solids"] == 6
    # six separate studs on a 40 mm pitch circle: the envelope is the circle plus one stud
    assert build.measurements["bbox_x"] == pytest.approx(90.0, abs=0.05)


def test_components_that_share_volume_are_an_interference_the_gate_refuses():
    overlapping = GeometrySpec.from_dict({"components": {
        "a": {"op": "box", "length": 20, "width": 20, "height": 20},
        "b": {"op": "box", "length": 20, "width": 20, "height": 20},
    }})
    build = compile_spec(overlapping)
    assert build.interferences and build.interferences[0][2] == pytest.approx(8000.0, rel=1e-6)
    verdict = geometry_gate(build, overlapping)
    assert not verdict.approved
    assert [c.name for c in verdict.failures] == ["interferences"]

    moved = GeometrySpec.from_dict({"components": {
        "a": {"op": "box", "length": 20, "width": 20, "height": 20},
        "b": {"op": "translate", "x": 40, "part": {"op": "box", "length": 20, "width": 20, "height": 20}},
    }})
    assert geometry_gate(compile_spec(moved), moved).approved


def test_a_constraint_the_part_violates_is_what_rejects_it():
    spec = GeometrySpec.from_dict({**TUBE, "constraints": ["bbox_z <= 150"]})
    verdict = geometry_gate(compile_spec(spec), spec)
    assert not verdict.approved
    assert "constraint:bbox_z <= 150" in [c.name for c in verdict.failures]
    assert "bbox_z" in verdict.feedback()


def test_the_published_validation_block_says_what_was_measured_and_what_was_not():
    spec = GeometrySpec.from_dict(TUBE)
    block = geometry_gate(compile_spec(spec), spec).to_dict()
    assert block["geometry_valid"] and block["watertight"] and block["interferences"] == 0
    assert block["constraints_satisfied"] and block["approved"]
    assert block["mesh_ready"] is None          # a mesher answers that, and none was asked


def test_a_step_written_from_the_build_reads_back_with_the_same_volume(tmp_path):
    spec = GeometrySpec.from_dict(TUBE)
    build = compile_spec(spec)
    written = export_build(build, tmp_path, formats=("step", "stl"))
    assert set(written) == {"part.step", "part.stl"}
    read_back = cq.importers.importStep(written["part.step"]).val()
    assert float(read_back.Volume()) == pytest.approx(build.measurements["volume"], rel=1e-6)


# --------------------------------------------------------------------------- variants
def test_variants_stay_inside_the_declared_ranges_and_repeat_with_the_seed():
    spec = GeometrySpec.from_dict({**TUBE, "parameters": {
        "od": {"value": 60, "low": 55, "high": 70}, "id": {"value": 50}, "length": {"value": 200}}})
    first = sample_variants(spec, 5, seed=7)
    assert first == sample_variants(spec, 5, seed=7)
    assert first != sample_variants(spec, 5, seed=8)
    assert all(55.0 <= v["od"] <= 70.0 for v in first)
    assert all(v["id"] == 50.0 and v["length"] == 200.0 for v in first)   # no range, never moves
    assert len({round(v["od"], 6) for v in first}) == 5                     # one per stratum, not clustered


def test_a_specification_with_nothing_to_vary_says_so():
    spec = GeometrySpec.from_dict(TUBE)
    with pytest.raises(ValueError, match="nothing to vary"):
        sample_variants(spec, 3)


# --------------------------------------------------------------------------- the loop
def test_the_model_is_asked_once_and_the_approved_part_is_what_was_built():
    llm = scripted(TUBE)
    result = generate_part("a pipe 200 mm long, 60 mm outside and 50 mm inside", llm=llm)
    assert result.approved and len(llm.prompts) == 1
    assert result.verdict.approved
    assert result.build.measurements["volume"] == pytest.approx(math.pi * (30 ** 2 - 25 ** 2) * 200, rel=1e-6)
    assert "APPROVED" in result.summary()


def test_a_refused_specification_is_repaired_and_both_attempts_are_kept():
    broken = {"parameters": {"od": 60}, "part": {"op": "cylinder", "diameter": "od", "height": "length"}}
    llm = scripted(broken, TUBE)
    result = generate_part("a pipe", llm=llm, max_repair_attempts=1)
    assert result.approved
    assert [a.status for a in result.attempts] == ["invalid", "approved"]
    assert "'length' is not a declared parameter" in result.attempts[0].feedback
    assert "YOUR PREVIOUS ANSWER" in llm.prompts[1] and "not a declared parameter" in llm.prompts[1]


def test_a_part_the_kernel_cannot_build_goes_back_with_the_kernel_message():
    impossible = {"part": {"op": "fillet", "radius": 40, "part": {"op": "box", "length": 10, "width": 10,
                                                                 "height": 10}}}
    llm = scripted(impossible, TUBE)
    result = generate_part("a part", llm=llm, max_repair_attempts=1)
    assert result.approved
    assert result.attempts[0].status == "build_error"
    assert "kernel refused" in result.attempts[0].feedback


def test_a_failed_constraint_goes_back_with_the_number_that_failed():
    too_long = {**TUBE, "constraints": ["bbox_z <= 150"]}
    llm = scripted(too_long, TUBE)
    result = generate_part("a pipe", llm=llm, max_repair_attempts=1)
    assert result.approved
    assert result.attempts[0].status == "rejected"
    assert "bbox_z=200" in result.attempts[0].feedback


def test_an_answer_that_is_not_json_is_a_refused_attempt_not_a_crash():
    llm = scripted("I would build a pipe of 200 mm.", TUBE)
    result = generate_part("a pipe", llm=llm, max_repair_attempts=1)
    assert result.approved
    assert result.attempts[0].status == "not_json"


def test_no_approved_part_means_no_part_and_the_last_refusal_is_reported():
    llm = scripted({"part": {"op": "torus", "r": 5}})
    result = generate_part("a ring", llm=llm, max_repair_attempts=1)
    assert not result.approved and result.status == "rejected"
    assert result.build is None and result.verdict is None
    assert "torus" in result.summary()


def test_variants_are_built_and_gated_without_asking_the_model_again():
    family = {**TUBE, "parameters": {
        "od": {"value": 60, "low": 55, "high": 70}, "id": {"value": 50}, "length": {"value": 200}}}
    llm = scripted(family)
    result = generate_part("a pipe family", llm=llm, variants=4, seed=3)
    assert len(llm.prompts) == 1
    assert len(result.variants) == 4 and all(v.status == "approved" for v in result.variants)
    assert len({round(v.parameters["od"], 6) for v in result.variants}) == 4


def test_a_variant_that_breaks_the_constraints_is_rejected_and_the_family_keeps_going():
    family = {**TUBE, "constraints": ["bbox_z <= 250"],
              "parameters": {"od": {"value": 60}, "id": {"value": 50},
                             "length": {"value": 200, "low": 200, "high": 400}}}
    result = generate_part("a pipe family", llm=scripted(family), variants=4, seed=1)
    statuses = [v.status for v in result.variants]
    assert "approved" in statuses and "rejected" in statuses


def test_the_run_writes_the_artifacts_and_the_specification_that_was_approved(tmp_path):
    result = generate_part("a pipe", llm=scripted(TUBE), out_dir=tmp_path, variants=2,
                           seed=1)
    files = result.artifacts
    assert {"part.step", "part.stl", "spec.json", "measurements.json", "report.json"} <= set(files)
    spec_written = GeometrySpec.from_dict(json.loads((tmp_path / "spec.json").read_text()))
    assert spec_written.components == result.spec.components
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "approved" and report["validation"]["approved"] is True


# --------------------------------------------------------------------------- the provider seam
class _StubMessages:
    def __init__(self, seen):
        self.seen = seen

    def create(self, **kwargs):
        block = types.SimpleNamespace(type="text", text='{"ok": true}')
        return types.SimpleNamespace(content=[block])


class _StubAnthropic:
    seen: dict = {}

    def __init__(self, **kwargs):
        _StubAnthropic.seen.clear()
        _StubAnthropic.seen.update(kwargs)
        self.messages = _StubMessages(_StubAnthropic.seen)


def test_the_base_url_reaches_the_anthropic_client(monkeypatch):
    """The gateway case: an endpoint speaking the Messages API is a ``base_url``, and it must arrive."""
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_StubAnthropic))
    from pinneapple_llm import call_llm

    text = call_llm("hello", provider="anthropic", model="claude-opus-5-5", api_key="k",
                    base_url="https://api.infinitemodel.app")
    assert text == '{"ok": true}'
    assert _StubAnthropic.seen["base_url"] == "https://api.infinitemodel.app"
    assert _StubAnthropic.seen["api_key"] == "k"


def test_without_a_base_url_the_sdk_is_left_to_its_own_default(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_StubAnthropic))
    from pinneapple_llm import call_llm

    call_llm("hello", provider="anthropic", api_key="k")
    assert "base_url" not in _StubAnthropic.seen
