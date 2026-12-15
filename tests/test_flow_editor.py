"""Phase 32: a pipeline is edited and run without a notebook.

The criterion is a property of the document, not of a canvas: an editor has to produce a valid flow, and the flow has
to run headlessly with its artifacts coming back. So the verbs live on ``Flow`` (``add_node``, ``connect``,
``disconnect``, ``remove_node``, ``set_params``, ``check``) and each of them either leaves the document valid or
raises with the reason — an edit cannot leave a flow that only fails later, on the run.

The last test is the one that decides it: two nodes built programmatically, saved, run through the engine, and the
mesh that comes back is the one the parameters asked for.
"""
from __future__ import annotations

import pytest

from pinneapple_flow.runtime import run
from pinneapple_flow.schema import Flow, FlowError, validate_flow


def _flow() -> Flow:
    flow = Flow(name="editor check", description="built by a script, not a notebook")
    flow.add_node("geo", "geometry.domain",
                  params={"dimension": 1, "x_range": [-1.0, 1.0], "time_dependent": True, "t_range": [0.0, 1.0]},
                  label="Domain")
    flow.add_node("mesh", "geometry.mesh", params={"n": 33, "n_t": 11}, label="Mesh")
    flow.connect("geo", "mesh", source_port="geometry", target_port="geometry")
    return flow


# ── the verbs ────────────────────────────────────────────────────────────────────────────────────────────
def test_a_flow_is_built_node_by_node_and_validates():
    flow = _flow()

    assert [n.id for n in flow.nodes] == ["geo", "mesh"]
    assert [(e.source, e.target) for e in flow.edges] == [("geo", "mesh")]
    assert flow.check() is flow
    assert validate_flow(flow) == []


def test_a_duplicate_node_id_is_refused():
    flow = _flow()

    with pytest.raises(FlowError, match="already in this flow"):
        flow.add_node("geo", "geometry.domain")


def test_a_node_id_the_format_does_not_allow_is_refused():
    with pytest.raises(FlowError, match="is not an identifier"):
        Flow(name="x").add_node("geo domain", "geometry.domain")


def test_connecting_a_node_that_is_not_there_names_it():
    flow = _flow()

    with pytest.raises(KeyError, match="ghost"):
        flow.connect("ghost", "mesh")


def test_a_node_cannot_be_connected_to_itself():
    flow = _flow()

    with pytest.raises(FlowError, match="cannot be connected to itself"):
        flow.connect("mesh", "mesh")


def test_the_same_edge_twice_is_refused():
    flow = _flow()

    with pytest.raises(FlowError, match="already connected"):
        flow.connect("geo", "mesh", source_port="geometry", target_port="geometry")


def test_removing_a_node_removes_the_edges_that_touched_it():
    """A dangling edge is the failure a canvas makes and a document must not keep."""
    flow = _flow()

    removed = flow.remove_node("mesh")

    assert removed.id == "mesh"
    assert [n.id for n in flow.nodes] == ["geo"]
    assert flow.edges == []


def test_disconnecting_reports_how_many_edges_went():
    flow = _flow()

    assert flow.disconnect("geo", "mesh") == 1
    assert flow.disconnect("geo", "mesh") == 0


def test_setting_a_parameter_keeps_the_rest_of_the_node():
    flow = _flow()

    flow.set_params("mesh", n=65)

    assert flow.node("mesh").params == {"n": 65, "n_t": 11}
    assert flow.node("mesh").label == "Mesh"


def test_check_raises_with_the_issues_when_the_flow_is_not_valid():
    flow = Flow(name="broken")
    flow.add_node("mesh", "geometry.mesh", params={"n": 33, "n_t": 11})     # its geometry input goes nowhere

    with pytest.raises(FlowError) as caught:
        flow.check()

    assert caught.value.issues, "the failure has to carry the issues, not only a message"


def test_a_cycle_is_refused_by_the_order():
    flow = Flow(name="cycle")
    flow.add_node("a", "geometry.mesh")
    flow.add_node("b", "geometry.mesh")
    flow.connect("a", "b", source_port="mesh", target_port="geometry")
    flow.connect("b", "a", source_port="mesh", target_port="geometry")

    with pytest.raises(FlowError, match="cycle"):
        flow.order()


# ── the document round trip ─────────────────────────────────────────────────────────────────────────────
def test_what_was_edited_is_what_is_saved_and_read_back(tmp_path):
    flow = _flow()

    path = flow.save(tmp_path / "flow.json")
    back = Flow.load(path)

    assert back.to_dict()["nodes"] == flow.to_dict()["nodes"]
    assert back.to_dict()["edges"] == flow.to_dict()["edges"]
    assert back.id == flow.id


# ── and it runs ─────────────────────────────────────────────────────────────────────────────────────────
def test_the_pipeline_runs_headless_and_returns_its_artifacts(tmp_path):
    flow = _flow()
    path = flow.save(tmp_path / "flow.json")

    result = run(path, workdir=tmp_path / "work")

    assert result.status == "done"
    assert {name: node["status"] for name, node in result.nodes.items()} == {"geo": "done", "mesh": "done"}
    mesh = result.nodes["mesh"]["outputs"]["mesh"]
    assert mesh["n"] == {"x": 33}
    assert mesh["n_t"] == 11
    assert mesh["geometry"]["bounds"] == {"x": [-1.0, 1.0]}


def test_editing_a_parameter_changes_what_the_run_produces(tmp_path):
    """The point of an editor: the edit reaches the engine, and the artifact is the evidence that it did."""
    flow = _flow()
    flow.set_params("mesh", n=65)
    path = flow.save(tmp_path / "flow.json")

    result = run(path, workdir=tmp_path / "work")

    assert result.nodes["mesh"]["outputs"]["mesh"]["n"] == {"x": 65}


def test_an_edit_that_breaks_the_flow_is_caught_before_the_run():
    flow = _flow()
    flow.remove_node("geo")

    with pytest.raises(FlowError):
        flow.check()
