"""The ``design.study`` node: a study document, a template or a sentence in, the study's answer out (#1036).

The node is the Flow face of :mod:`pinneapple_analysis.design_study`. It refuses the case it cannot serve honestly --
a document whose evaluator is a solver this node cannot bind -- instead of running something else and calling it that.
"""
from __future__ import annotations

import pytest

from pinneapple_flow.nodes_ext import (
    design_study as node,  # importing the module registers the type
)
from pinneapple_flow.registry import REGISTRY
from pinneapple_flow.runtime import NodeContext

DEFAULTS = {"study": {}, "template": "", "sentence": "", "out_dir": ""}


def _run(tmp_path, **params):
    ctx = NodeContext("n1", "design.study", tmp_path, lambda message: None)
    out = node.design_study(ctx, {}, {**DEFAULTS, **params})
    return ctx, out


def test_the_node_is_registered_and_declares_its_four_parameters() -> None:
    spec = REGISTRY.get("design.study")
    assert spec.type == "design.study"
    assert [p.name for p in spec.params] == ["study", "template", "sentence", "out_dir"]
    assert [port.name for port in spec.outputs] == ["metrics"]


def test_a_template_runs_and_reports_its_answer(tmp_path) -> None:
    ctx, out = _run(tmp_path, template="polar_surrogate", out_dir=str(tmp_path / "run"))
    metrics = {k: (v["value"] if isinstance(v, dict) else v) for k, v in out["metrics"].items()}
    assert metrics["verdict"] == "done"
    assert metrics["pareto.size"] >= 1
    assert ctx.report["tables"], "the Pareto front is shown as a table"
    assert "surrogate" in ctx.report["summary"]


def test_a_sentence_is_read_first_and_every_number_it_gave_is_reported(tmp_path) -> None:
    ctx, out = _run(tmp_path, sentence="Minimise the drag of the wing, keeping the mass within 5 % of the reference",
                    out_dir=str(tmp_path / "run"))
    read = {k: v for k, v in out["metrics"].items() if k.startswith("read.")}
    assert read, "a number the sentence gave has to appear in the report with its field"
    assert any("5 %" in str(v.get("how", "")) for v in read.values())
    assert "wing" in ctx.report["summary"]


def test_two_candidates_are_refused_instead_of_winning_by_order(tmp_path) -> None:
    with pytest.raises(ValueError, match="give exactly one of study, template or sentence"):
        _run(tmp_path, template="wing_vlm", sentence="the wing")


def test_no_candidate_is_refused_too(tmp_path) -> None:
    with pytest.raises(ValueError, match="give exactly one of study, template or sentence"):
        _run(tmp_path)


def test_a_hand_written_document_is_refused_with_the_tool_it_names(tmp_path) -> None:
    """The node can bind a template's evaluator; it cannot invent the one a document names."""
    from pinneapple_analysis.design_study import templates
    document = templates.load_template("race_car_openfoam").to_dict()
    with pytest.raises(ValueError, match="needs an evaluator this node cannot bind"):
        _run(tmp_path, study=document)
