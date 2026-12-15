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


# --------------------------------------------------------------------------- paths, loft and mates
def test_a_swept_pipe_along_a_polyline_measures_its_centre_line_times_the_section():
    spec = GeometrySpec.from_dict({
        "part": {"op": "sweep", "diameter": 30,
                 "path": {"kind": "polyline", "points": [[0, 0, 0], [200, 0, 0], [200, 200, 0], [200, 200, 150]]}},
    })
    build = compile_spec(spec)
    assert build.measurements["volume"] == pytest.approx(math.pi * 15 ** 2 * (200 + 200 + 150), rel=1e-6)


def test_a_helix_coil_measures_the_length_of_its_centre_line():
    spec = GeometrySpec.from_dict({
        "parameters": {"pitch": 40, "turns": 5},
        "part": {"op": "sweep", "diameter": 12,
                 "path": {"kind": "helix", "radius": 60, "pitch": "pitch", "turns": "turns"}},
    })
    build = compile_spec(spec)
    length = 5 * math.sqrt((2 * math.pi * 60) ** 2 + 40 ** 2)   # one turn: circumference unrolled with the pitch
    assert build.measurements["volume"] == pytest.approx(math.pi * 6 ** 2 * length, rel=1e-6)
    # the centre line rises the helix's own height; the tube around it adds its diameter top and bottom
    assert build.measurements["bbox_z"] == pytest.approx(200.0 + 12.0, abs=0.1)
    assert build.measurements["bbox_x"] == pytest.approx(120.0 + 12.0, abs=0.1)


def test_a_ruled_loft_between_two_circles_is_the_frustum_formula():
    spec = GeometrySpec.from_dict({
        "part": {"op": "loft", "ruled": True,
                 "sections": [{"z": 0, "diameter": 100}, {"z": 50, "diameter": 40}]},
    })
    build = compile_spec(spec)
    frustum = math.pi * 50 / 3 * (50 ** 2 + 50 * 20 + 20 ** 2)
    assert build.measurements["volume"] == pytest.approx(frustum, rel=2e-3)
    assert build.measurements["bbox_z"] == pytest.approx(50.0)


def test_a_path_kind_outside_the_catalogue_is_refused():
    with pytest.raises(SpecError, match="polyline, helix"):
        GeometrySpec.from_dict({"part": {"op": "sweep", "diameter": 10, "path": {"kind": "spline"}}})


def test_a_section_that_is_neither_a_circle_nor_a_polygon_is_refused():
    with pytest.raises(SpecError, match="either a circle"):
        GeometrySpec.from_dict({"part": {"op": "loft",
                                         "sections": [{"z": 0}, {"z": 10, "diameter": 5}]}})


def test_a_mate_puts_the_part_on_the_named_component_and_the_gate_sees_no_interference():
    spec = GeometrySpec.from_dict({
        "parameters": {"body_h": 100},
        "components": {
            "body": {"op": "tube", "outer_diameter": 60, "inner_diameter": 50, "height": "body_h"},
            "cap": {"op": "mate", "to": "body", "gap": 2,
                    "part": {"op": "cylinder", "diameter": 70, "height": 8}},
        },
        "constraints": ["n_interferences == 0", "cap_bbox_z <= 8"],
    })
    build = compile_spec(spec)
    assert build.measurements["bbox_z"] == pytest.approx(110.0)      # 100 of body + 2 of gap + 8 of cap
    assert build.measurements["cap_bbox_z"] == pytest.approx(8.0)
    assert geometry_gate(build, spec).approved


def test_a_component_placed_by_translate_is_checked_where_the_request_put_it():
    """A request that says where a branch sits is only checked if the answer constrains the position."""
    body = {
        "parameters": {"shell_od": 320, "shell_id": 300, "shell_h": 800, "nozzle_d": 60, "nozzle_h": 80},
        "components": {
            "shell": {"op": "tube", "outer_diameter": "shell_od", "inner_diameter": "shell_id",
                      "height": "shell_h"},
            "nozzle": {"op": "translate", "x": 190, "z": 650,
                       "part": {"op": "cylinder", "diameter": "nozzle_d", "height": "nozzle_h"}},
        },
        "constraints": ["nozzle_z_min >= 610"],
    }
    spec = GeometrySpec.from_dict(body)
    build = compile_spec(spec)
    assert build.measurements["nozzle_z_min"] == pytest.approx(650.0)
    assert build.measurements["nozzle_z_max"] == pytest.approx(730.0)
    assert build.measurements["nozzle_x_max"] == pytest.approx(220.0)
    assert geometry_gate(build, spec).approved

    low = {**body, "components": {**body["components"],
                                  "nozzle": {**body["components"]["nozzle"], "z": 60}}}
    misplaced = GeometrySpec.from_dict(low)
    verdict = geometry_gate(compile_spec(misplaced), misplaced)
    assert not verdict.approved
    assert "constraint:nozzle_z_min >= 610" in [c.name for c in verdict.failures]


def test_a_mate_naming_a_component_that_does_not_exist_is_refused():
    with pytest.raises(SpecError, match="not one of the components"):
        GeometrySpec.from_dict({"components": {
            "cap": {"op": "mate", "to": "body", "part": {"op": "sphere", "diameter": 10}}}})


def test_components_that_mate_in_a_cycle_are_refused_with_the_cycle():
    spec = GeometrySpec.from_dict({"components": {
        "a": {"op": "mate", "to": "b", "part": {"op": "sphere", "diameter": 10}},
        "b": {"op": "mate", "to": "a", "part": {"op": "sphere", "diameter": 10}}}})
    with pytest.raises(Exception, match="cycle"):
        compile_spec(spec)


# --------------------------------------------------------------------------- a drawing read into the IR
def _drawing(path, width=50.0, height=30.0, thickness=12.0, closed=True):
    ezdxf = pytest.importorskip("ezdxf")
    doc = ezdxf.new()
    msp = doc.modelspace()
    corners = [(0, 0), (width, 0), (width, height), (0, height)]
    msp.add_lwpolyline(corners if closed else corners[:3], close=closed)
    if thickness:
        msp.add_linear_dim(base=(-10, 0), p1=(0, 0), p2=(thickness, 0)).render()
    doc.saveas(str(path))
    return str(path)


def test_a_drawing_becomes_a_specification_that_builds_to_the_drawing_size(tmp_path):
    pytest.importorskip("ezdxf")
    from pinneapple_design.generative.drawing import spec_from_dxf

    read = spec_from_dxf(_drawing(tmp_path / "plate.dxf"), thickness_mm=12.0)
    assert read.thickness_source == "given by the caller"
    build = compile_spec(read.spec)
    assert build.measurements["bbox_x"] == pytest.approx(50.0)
    assert build.measurements["bbox_y"] == pytest.approx(30.0)
    assert build.measurements["bbox_z"] == pytest.approx(12.0)
    assert build.measurements["volume"] == pytest.approx(50 * 30 * 12, rel=1e-6)
    assert geometry_gate(build, read.spec).approved
    assert read.spec.missing and "holes" in read.spec.missing[0]


def test_the_drawing_states_the_thickness_when_the_caller_does_not(tmp_path):
    pytest.importorskip("ezdxf")
    from pinneapple_design.generative.drawing import spec_from_dxf

    read = spec_from_dxf(_drawing(tmp_path / "plate.dxf", thickness=12.0))
    assert read.spec.parameters["thickness"].value == pytest.approx(12.0)
    assert "DIMENSION" in read.thickness_source


def test_a_drawing_without_a_thickness_anywhere_is_refused_rather_than_guessed(tmp_path):
    pytest.importorskip("ezdxf")
    from pinneapple_design.generative.drawing import spec_from_dxf

    with pytest.raises(SpecError, match="states no thickness"):
        spec_from_dxf(_drawing(tmp_path / "plate.dxf", thickness=0))


def test_a_drawing_whose_contour_does_not_close_is_refused_before_a_specification_exists(tmp_path):
    pytest.importorskip("ezdxf")
    from pinneapple_design.generative.drawing import spec_from_dxf

    with pytest.raises(SpecError, match="did not measure cleanly"):
        spec_from_dxf(_drawing(tmp_path / "open.dxf", closed=False), thickness_mm=5.0)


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


def test_the_answer_gets_room_for_a_whole_specification():
    """Regression: the provider layer's 1024-token default cut a real answer off after its parameters, and the
    validator refused it as "neither part nor components" -- a wrong reason for a truncated reply."""
    seen: dict = {}

    class Recording(LLMAssist):
        def ask_text(self, prompt, system="", module="unknown", **kw):
            seen.update(kw, has_prompt=bool(prompt), has_system=bool(system))
            return json.dumps(TUBE)

    result = generate_part("a pipe", llm=Recording(), max_tokens=4096)
    assert seen["max_tokens"] == 4096
    assert seen["has_prompt"] and seen["has_system"]
    assert result.approved                       # the answer came back as text and was parsed here


def test_the_answer_is_asked_for_as_text_not_through_a_json_tool():
    """Measured on the gateway: with the JSON tool offered, the model answered with only the parameters object;
    asked for the same object in text, it returned the whole specification. The IR is the check, not the tool."""
    seen: dict = {}

    class Recording(LLMAssist):
        def ask_text(self, prompt, system="", module="unknown", **kw):
            seen.update(kw)
            return "```json\n" + json.dumps(TUBE) + "\n```"     # fenced, as a text answer often is

    assert generate_part("a pipe", llm=Recording()).approved
    assert not seen.get("json_mode", False)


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


def test_variants_of_an_approved_specification_are_built_without_asking_any_model():
    from pinneapple_design.generative.engine import generate_variants

    spec = GeometrySpec.from_dict({**TUBE, "parameters": {
        "od": {"value": 60, "low": 55, "high": 70}, "id": {"value": 50}, "length": {"value": 200}}})
    result = generate_variants(spec, 3, seed=5)
    assert result.approved and len(result.variants) == 3
    assert [v.status for v in result.variants] == ["approved"] * 3
    assert result.attempts[0].role == "rebuild"


def test_the_run_writes_the_artifacts_and_the_specification_that_was_approved(tmp_path):
    result = generate_part("a pipe", llm=scripted(TUBE), out_dir=tmp_path, variants=2,
                           seed=1)
    files = result.artifacts
    assert {"part.step", "part.stl", "spec.json", "measurements.json", "report.json"} <= set(files)
    spec_written = GeometrySpec.from_dict(json.loads((tmp_path / "spec.json").read_text()))
    assert spec_written.components == result.spec.components
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "approved" and report["validation"]["approved"] is True


def test_the_report_lists_the_variants_it_generated(tmp_path):
    """Regression: the report used to be written before the variants ran, so the record of a family said none."""
    family = {**TUBE, "parameters": {
        "od": {"value": 60, "low": 55, "high": 70}, "id": {"value": 50}, "length": {"value": 200}}}
    generate_part("a pipe family", llm=scripted(family), variants=2, seed=1, out_dir=tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert len(report["variants"]) == 2
    assert all(v["status"] == "approved" for v in report["variants"])
    assert len({round(v["parameters"]["od"], 6) for v in report["variants"]}) == 2


# --------------------------------------------------------------------------- the queue
def _queue(tmp_path):
    from pinneapple_design.generative import jobs

    return jobs


def test_a_job_is_queued_with_its_text_and_read_back_from_disk(tmp_path):
    jobs = _queue(tmp_path)
    record = jobs.enqueue("a pipe 200 mm long", variants=3, root=tmp_path / "queue")
    assert record["status"] == "queued" and record["variants"] == 3
    read = jobs.status(record["id"], root=tmp_path / "queue")
    assert read["requirements"] == "a pipe 200 mm long" and read["status"] == "queued"
    assert jobs.status("nope", root=tmp_path / "queue") is None
    assert [r["id"] for r in jobs.listing(root=tmp_path / "queue")] == [record["id"]]


def test_an_empty_request_is_refused_before_it_takes_a_place_in_the_queue(tmp_path):
    jobs = _queue(tmp_path)
    with pytest.raises(ValueError, match="requirements are empty"):
        jobs.enqueue("   ", root=tmp_path / "queue")
    with pytest.raises(ValueError, match="variants"):
        jobs.enqueue("a pipe", variants=-1, root=tmp_path / "queue")


def test_the_worker_generates_the_job_and_writes_its_artifacts(tmp_path, monkeypatch):
    """The worker is the seam: one job in, `result.json` and the STEP out, with no HTTP anywhere."""
    jobs = _queue(tmp_path)
    monkeypatch.setenv("PINNEAPPLE_CAD_JOBS", str(tmp_path / "queue"))
    record = jobs.enqueue("a pipe 200 mm long, 60 mm outside, 50 mm inside")

    seen = {}

    def fake_generate(requirements, **kwargs):
        seen.update(kwargs)
        answer = LLMAssist(call=lambda prompt, system: json.dumps(TUBE))
        result = generate_part(requirements, llm=answer, **kwargs)
        return result

    monkeypatch.setattr("pinneapple_design.generative.engine.generate_part", fake_generate)
    done = jobs.drain(limit=1, worker="test")
    assert len(done) == 1 and done[0]["status"] == "done" and done[0]["approved"] is True
    assert seen["out_dir"].name == "out"

    read = jobs.status(record["id"])
    assert read["result"]["status"] == "approved" and read["result"]["validation"]["approved"] is True
    files = jobs.artifact_files(record["id"])
    assert {"part_part.step", "part_part.stl", "report.json", "spec.json"} <= {p.name for p in files}
    assert jobs.artifact_path(record["id"], "spec.json").is_file()
    # the queue is empty once drained
    assert jobs.claim() is None


def test_an_artifact_name_that_climbs_out_of_the_job_directory_is_refused(tmp_path, monkeypatch):
    jobs = _queue(tmp_path)
    monkeypatch.setenv("PINNEAPPLE_CAD_JOBS", str(tmp_path / "queue"))
    record = jobs.enqueue("a pipe")
    (tmp_path / "queue" / record["id"] / "out").mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("not yours", encoding="utf-8")
    assert jobs.artifact_path(record["id"], "../secret.txt") is None
    assert jobs.artifact_path(record["id"], "../../../etc/passwd") is None


def test_a_job_whose_generation_raises_is_failed_with_the_reason_and_not_retried(tmp_path, monkeypatch):
    jobs = _queue(tmp_path)
    monkeypatch.setenv("PINNEAPPLE_CAD_JOBS", str(tmp_path / "queue"))
    jobs.enqueue("a pipe")

    def boom(*args, **kwargs):
        raise RuntimeError("the model endpoint answered 401")

    monkeypatch.setattr("pinneapple_design.generative.engine.generate_part", boom)
    done = jobs.drain(limit=1)
    assert done[0]["status"] == "failed" and "401" in done[0]["reason"]
    assert jobs.claim() is None                       # a failed job does not go back to the queue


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


def test_a_long_json_answer_split_across_tool_calls_is_merged_not_truncated(monkeypatch):
    """Regression from a real run: the model returned `parameters` in one call to the JSON tool and the rest in a
    second, and taking only the first left a specification with no components."""
    blocks = [types.SimpleNamespace(type="tool_use", name="return_json", input={"parameters": {"od": 60}}),
              types.SimpleNamespace(type="tool_use", name="return_json",
                                    input={"part": {"op": "sphere", "diameter": "od"}})]

    class Split:
        def __init__(self, **kwargs):
            self.messages = types.SimpleNamespace(create=lambda **_: types.SimpleNamespace(content=blocks))

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Split))
    from pinneapple_llm import call_llm

    answer = json.loads(call_llm("design it", provider="anthropic", api_key="k", json_mode=True))
    assert set(answer) == {"parameters", "part"}
    assert GeometrySpec.from_dict(answer).components["part"]["op"] == "sphere"


def test_without_a_base_url_the_sdk_is_left_to_its_own_default(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_StubAnthropic))
    from pinneapple_llm import call_llm

    call_llm("hello", provider="anthropic", api_key="k")
    assert "base_url" not in _StubAnthropic.seen
