"""The analyses of the registry as flow nodes (#1696).

What is checked here is the promise of the issue, one acceptance line at a time:

* every registered analysis has a node in the palette, and the node's form is the analysis's own card -- the inputs
  with their unit and range, pre-filled from the card's example;
* the output ports are the declared outputs, so a quantity travels **by name** from one analysis to the next (``f``
  of the friction factor into ``f`` of the pressure drop), and a wired edge wins over the form value;
* the status the analysis returns is the step's outcome: ``insufficient_data`` and ``not_applicable`` are a node that
  did not run with the analysis's own reason, ``warning`` / ``bad`` are carried with their severity, and ``stop_on``
  lets a flow stop on a judgement instead of carrying it forward;
* the recorded run of the two-analysis chain finished (``flows/examples/measured.json``);
* the coverage command lists the nodes and the module of the contract has its node.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_core.analysis import (
    InputSpec,
    NotEnoughData,
    OutputSpec,
    analyses,
    analysis,
    get_analysis,
    unregister_analysis,
)
from pinneapple_core.analysis.contracts import Finding, Severity, Status
from pinneapple_core.workflows import StepFailed
from pinneapple_flow import coverage, palette
from pinneapple_flow.nodes import analysis_cards
from pinneapple_flow.registry import REGISTRY
from pinneapple_flow.runtime import NodeContext, NotRun, run

FLOW = "src/pinneapple_flow/flows/analysis_chain.json"


@pytest.fixture
def ctx(tmp_path):
    return NodeContext("node", "analysis.test", tmp_path, lambda _m: None)


@pytest.fixture
def temporary_analyses():
    """Two analyses written for the tests, registered and removed again, so the library's own list is untouched."""
    made = []

    @analysis("test.judgement", label="A judgement", inputs={"x": InputSpec(unit="-")},
              outputs={"y": OutputSpec(unit="-")}, describe="y = {y:.1f}")
    def judgement(x):
        return Finding(metrics={"y": x}, status=Status.BAD, severity=Severity.HIGH,
                       message="x is outside the range this model holds in")

    @analysis("test.missing", label="Not enough data", inputs={"x": InputSpec()}, outputs={"y": OutputSpec()},
              describe="y = {y:.1f}")
    def missing(x):
        raise NotEnoughData("the window is 3 samples long and 30 are needed")

    made = ["test.judgement", "test.missing"]
    try:
        yield made
    finally:
        for name in made:
            try:
                unregister_analysis(name)
            except Exception:  # noqa: BLE001 - already gone is the state we want
                pass


# --------------------------------------------------------------------------- the palette
def test_every_registered_analysis_has_a_node():
    missing = [a for a in analyses() if analysis_cards.PREFIX + a not in REGISTRY.types()]
    assert missing == [], f"analyses with no node in the palette: {missing}"


def test_the_form_is_the_card_of_the_analysis():
    for analysis_id in analyses():
        card = get_analysis(analysis_id).card()
        spec = REGISTRY[analysis_cards.PREFIX + analysis_id]
        declared = set(card["inputs"])
        assert declared <= {p.name for p in spec.params}, analysis_id
        for name, declared_input in card["inputs"].items():
            param = spec.param(name)
            assert param.kind == analysis_cards._PARAM_KIND.get(declared_input.get("kind", "number"), "float")
            assert param.default == card["example"].get(name), name
            if declared_input.get("unit"):
                assert declared_input["unit"] in param.help, name
            if declared_input.get("max") is not None:
                assert f"<= {declared_input['max']:g}" in param.help, name


def test_the_output_ports_are_the_declared_outputs_and_the_result_of_the_call():
    for analysis_id in analyses():
        card = get_analysis(analysis_id).card()
        spec = REGISTRY[analysis_cards.PREFIX + analysis_id]
        names = [p.name for p in spec.outputs]
        assert list(card["outputs"]) == [n for n in names if n != "metrics"], analysis_id
        assert spec.output("metrics").type == "metrics"


def test_the_inputs_are_also_ports_so_a_chain_can_wire_them():
    spec = REGISTRY["analysis.pipe.darcy_pressure_drop"]
    for name in ("f", "L", "D", "rho", "U"):
        port = spec.input(name)
        assert port is not None and port.type == "quantity"
        assert port.required is False, "an input that the form already fills must not be a required edge"


def test_the_node_is_that_analysiss_form_prefilled_from_its_example():
    spec = REGISTRY["analysis.pipe.friction_factor"]
    assert spec.title == "Darcy friction factor"
    assert spec.resolved({})["Re"] == 45_000.0
    assert spec.resolved({})["rel_rough"] == 0.00045
    assert palette.section_of(spec) == analysis_cards.SECTION
    assert "analysis.pipe.friction_factor" in palette.SECTION_OF


# --------------------------------------------------------------------------- running one
def test_a_wired_input_wins_over_the_form(ctx):
    spec = REGISTRY["analysis.pipe.friction_factor"]
    from_form = spec.fn(ctx, {}, spec.resolved({"Re": 45_000.0}))
    wired = spec.fn(ctx, {"Re": 2_000.0}, spec.resolved({"Re": 45_000.0}))
    assert from_form["regime"] != wired["regime"] or from_form["f"] != wired["f"]
    assert wired["metrics"]["inputs"]["Re"] == 2_000.0
    assert from_form["metrics"]["inputs"]["Re"] == 45_000.0


def test_the_sentence_of_the_analysis_is_the_summary_of_the_node(ctx):
    spec = REGISTRY["analysis.pipe.friction_factor"]
    spec.fn(ctx, {}, spec.resolved({}))
    assert ctx.report["summary"].startswith("f = 0.0228")
    assert "turbulent" in ctx.report["summary"]
    assert ctx.report["metrics"]["f"]["value"] == pytest.approx(0.022831, rel=1e-4)


def test_a_missing_input_is_a_step_that_did_not_run(ctx, temporary_analyses):
    spec = get_analysis("test.missing")
    with pytest.raises(NotRun) as exc:
        analysis_cards._call(ctx, {}, {"x": 1.0}, spec)
    assert "the window is 3 samples long" in exc.value.reason


def test_a_bad_judgement_is_carried_with_its_severity(ctx, temporary_analyses):
    spec = get_analysis("test.judgement")
    out = analysis_cards._call(ctx, {}, {"x": 1.0, "stop_on": "never"}, spec)
    assert out["y"] == 1.0
    assert ctx.report["metrics"]["status"]["value"] == "bad"
    assert ctx.report["metrics"]["severity"]["value"] == "high"
    assert any("severity high" in w for w in ctx.report["warnings"])
    assert out["metrics"]["status"] == "bad" and out["metrics"]["severity"] == "high"


@pytest.mark.parametrize(("stop_on", "stops"), [("never", False), ("warning", True), ("bad", True)])
def test_stop_on_turns_a_judgement_into_a_flow_that_stops(ctx, temporary_analyses, stop_on, stops):
    spec = get_analysis("test.judgement")
    if not stops:
        analysis_cards._call(ctx, {}, {"x": 1.0, "stop_on": stop_on}, spec)
        return
    with pytest.raises(StepFailed) as exc:
        analysis_cards._call(ctx, {}, {"x": 1.0, "stop_on": stop_on}, spec)
    assert "stopped on the analysis's judgement" in str(exc.value)


def test_the_payload_does_not_point_back_at_itself(ctx):
    spec = REGISTRY["analysis.pipe.friction_factor"]
    out = spec.fn(ctx, {}, spec.resolved({}))
    assert out["metrics"]["outputs"] == {"f": out["f"], "regime": out["regime"]}
    json.dumps(out)                     # a cycle here is a RecursionError in every report writer


# --------------------------------------------------------------------------- two analyses, end to end
def test_two_analyses_run_end_to_end(tmp_path):
    doc = json.loads(open(FLOW).read())
    res = run(doc, workdir=str(tmp_path / "w"))
    assert res.status == "done", {k: v.get("error") for k, v in res.nodes.items()}
    friction = res.nodes["friction"]["report"]
    drop = res.nodes["drop"]["report"]
    assert friction["metrics"]["status"]["value"] == "ok"
    assert drop["metrics"]["status"]["value"] == "ok"
    # the f the first analysis returned is the f the second one used: one edge, one number
    assert drop["metrics"]["f"]["value"] == pytest.approx(friction["metrics"]["f"]["value"])
    assert drop["metrics"]["dp"]["value"] == pytest.approx(104_159.16, rel=1e-5)


def test_the_chain_is_recorded_as_a_finished_run():
    from pinneapple_flow.examples import measured
    rec = measured()["analyses/analysis_chain"]["full"]
    assert rec["status"] == "done"
    assert set(rec["nodes"].values()) == {"done"}, rec["nodes"]


# --------------------------------------------------------------------------- the gate
def test_coverage_lists_the_generated_nodes():
    rows = {r["module"]: r for r in coverage.coverage()}
    assert "analysis.pipe.friction_factor" in rows["pinneapple_core.analysis"]["nodes"]
    assert "analysis.pipe.darcy_pressure_drop" in rows["pinneapple_core.analysis"]["nodes"]
    assert coverage.counts()["unreached"] == 0


def test_the_gate_of_the_flow_package_is_green():
    from pinneapple_flow.__main__ import main
    assert main(["coverage", "-o", "/dev/null"]) == 0
