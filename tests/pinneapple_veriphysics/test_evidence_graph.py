"""The Evidence Graph: pinned hashes, propagated staleness, incremental re-verification and the pipeline gate.

The entity used here is a small stand-in so the graph can be tested without a physics model; the last two tests run the
real verifiers the library ships for the mass-spring-damper and the chain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from pinneapple_physics.mechanical import ChainSystem, MassSpringDamper
from pinneapple_veriphysics.evidence_graph import (
    Evidence,
    EvidenceGraph,
    IncompleteEvidence,
    entity_reference,
    register_verifier,
    registered_kinds,
)

CALLS: dict[str, int] = {}


@dataclass(frozen=True)
class Node:
    """A stand-in entity: a name, a value that changes its hash, and the nodes it depends on."""

    name: str
    value: float = 1.0
    kind: str = "test:node"
    deps: tuple = field(default=())
    validity: dict = field(default_factory=dict)

    def describe(self):
        return {"name": self.name, "value": self.value}

    def dependencies(self):
        return self.deps


@register_verifier("test:node")
def _verify_node(node: Node) -> dict:
    CALLS[node.name] = CALLS.get(node.name, 0) + 1
    status = "approved" if node.value > 0 else "rejected"
    return {"status": status, "metrics": {"value": node.value}, "thresholds": {"value": 0.0},
            "validity_domain": node.validity, "message": f"value {node.value:g}"}


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def test_an_entity_is_identified_by_a_hash_of_its_own_definition():
    a = Node("a", 1.0)
    b = Node("a", 2.0)
    id_a, kind_a, hash_a = entity_reference(a)
    id_b, _, hash_b = entity_reference(b)
    assert id_a == id_b == "a" and kind_a == "test:node"
    assert hash_a != hash_b                     # the parameter changed, so this is a different entity version


def test_verifying_through_a_graph_records_the_evidence_and_its_verifier():
    graph = EvidenceGraph()
    evidence = graph.verify(Node("a", 1.0))
    assert evidence.status == "approved" and evidence.metrics == {"value": 1.0}
    assert evidence.provenance["verifier"] == "_verify_node"
    assert graph.status("a") == "approved"
    assert "approved" in graph.report()


def test_a_changed_dependency_makes_everything_downstream_stale():
    a = Node("a", 1.0)
    b = Node("b", 1.0, deps=(a,))
    c = Node("c", 1.0, deps=(b,))
    graph = EvidenceGraph()
    graph.verify(c)                              # verifies a, b and c in dependency order
    assert set(graph.entities) == {"a", "b", "c"} and not graph.stale()

    graph.verify(Node("a", 2.0), force=True)     # a new version of a
    assert graph.status("a") == "approved"       # a itself is current again
    assert graph.status("b") == "stale" and graph.status("c") == "stale"
    assert "moved from" in graph.stale()["b"]


def test_incremental_revalidation_runs_only_what_is_stale():
    a = Node("a", 1.0)
    b = Node("b", 1.0, deps=(a,))
    d = Node("d", 1.0)                           # unrelated: must not be re-verified
    graph = EvidenceGraph()
    graph.verify(b)
    graph.verify(d)
    assert CALLS == {"a": 1, "b": 1, "d": 1}

    graph.verify(Node("a", 2.0))                 # a new version of a: b goes stale, d is untouched
    assert graph.status("b") == "stale" and graph.status("d") == "approved"
    before = dict(CALLS)
    graph.verify(Node("b", 1.0, deps=(Node("a", 2.0),)), incremental=True)
    assert CALLS["b"] == before["b"] + 1         # b re-ran
    assert CALLS["a"] == before["a"]             # a did not: its evidence is already at the hash it carries
    assert CALLS["d"] == before["d"]             # and the unrelated entity was never touched
    assert graph.status("b") == "approved"


def test_a_full_revalidation_is_asked_for_explicitly():
    a = Node("a", 1.0)
    b = Node("b", 1.0, deps=(a,))
    graph = EvidenceGraph()
    graph.verify(b)
    graph.verify(b, force=True)
    assert CALLS == {"a": 1, "b": 2} or CALLS == {"a": 2, "b": 2}


def test_the_gate_refuses_a_stale_entity_and_names_what_blocks_it():
    a = Node("a", 1.0)
    b = Node("b", 1.0, deps=(a,))
    graph = EvidenceGraph()
    graph.verify(b)
    assert graph.require("b").status == "approved"

    graph.invalidate("a", "the dataset was regenerated")
    with pytest.raises(IncompleteEvidence) as err:
        graph.require("b")
    assert err.value.entity_id == "b" and err.value.status == "stale"
    assert "a" in err.value.blocking
    assert "dataset was regenerated" in str(err.value)


def test_the_gate_refuses_a_rejected_entity():
    graph = EvidenceGraph()
    graph.verify(Node("a", -1.0))
    with pytest.raises(IncompleteEvidence) as err:
        graph.require("a")
    assert err.value.status == "rejected"


def test_the_gate_refuses_inputs_outside_the_validated_domain():
    graph = EvidenceGraph()
    graph.verify(Node("a", 1.0, validity={"load": (0.0, 10.0)}))
    assert graph.require("a", inputs={"load": 5.0}).status == "approved"
    with pytest.raises(IncompleteEvidence) as err:
        graph.require("a", inputs={"load": 50.0})
    assert "outside its validity domain" in str(err.value)
    with pytest.raises(IncompleteEvidence):
        graph.require("a", inputs={"temperature": 1.0})       # a name the evidence says nothing about


def test_a_domain_that_was_never_declared_covers_nothing():
    evidence = Evidence("a", "test:node", "h", "approved")
    ok, outside = evidence.covers({"anything": 1.0})
    assert not ok and "no validated domain declared" in outside[0]


def test_an_unknown_kind_is_not_run_and_says_which_kinds_exist():
    graph = EvidenceGraph()
    evidence = graph.verify(Node("x", 1.0, kind="test:nao-registrado"))
    assert evidence.status == "not run"
    assert "no verifier is registered" in evidence.message and "test:node" in evidence.message


def test_the_graph_survives_a_round_trip_through_json():
    a = Node("a", 1.0, validity={"load": (0.0, 10.0)})
    b = Node("b", 1.0, deps=(a,))
    graph = EvidenceGraph()
    graph.verify(b)
    graph.invalidate("a", "revisado")
    restored = EvidenceGraph.from_dict(graph.to_dict())
    assert restored.status("a") == "stale" and restored.status("b") == "stale"
    assert restored.evidence("b").dependencies == graph.evidence("b").dependencies
    assert "stale" in restored.report()


def test_verify_without_a_graph_verifies_one_entity():
    from pinneapple_veriphysics.evidence_graph import verify

    assert verify(Node("a", 1.0)).status == "approved"
    assert verify(Node("a", 1.0, kind="test:nao-registrado")).status == "not run"


def test_the_structural_verifiers_are_shipped_and_reach_a_verdict():
    assert "pinneapple_physics.mechanical.mass_spring_damper.MassSpringDamper" in registered_kinds()
    graph = EvidenceGraph()
    component = graph.verify(MassSpringDamper(1.0, 0.5, 10.0, 1.0))
    assert component.status == "approved"
    assert component.metrics["equation of motion"] < 1e-6
    chain = graph.verify(ChainSystem.uniform(4))
    assert chain.status == "approved" and chain.provenance["n_dof"] == 4
    # a component verifies against nothing else, and it declares no domain until someone measures one
    assert component.dependencies == ()
    with pytest.raises(IncompleteEvidence):
        graph.require(component.entity_id, inputs={"damping": 0.5})
