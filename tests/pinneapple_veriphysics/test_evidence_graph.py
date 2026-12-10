"""The Evidence Graph: pinned hashes, propagated staleness, incremental re-verification, scopes and the pipeline gate.

The entity used here is a small stand-in so the graph can be tested without a physics model; the tests at the end run the
real verifiers the library ships for the mass-spring-damper, the chain and the junctions between its elements.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import pytest

from pinneapple_physics.mechanical import ChainSystem, MassSpringDamper
from pinneapple_veriphysics.evidence_graph import (
    SCOPES,
    Evidence,
    EvidenceGraph,
    IncompleteEvidence,
    entity_reference,
    is_interface_kind,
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


# --------------------------------------------------------------------------- scopes: approved *as what*
def test_a_scope_asks_the_same_graph_a_further_question():
    a = Node("a", 1.0)
    b = Node("b", 1.0, deps=(a,))
    graph = EvidenceGraph()
    graph.verify(b)
    assert graph.validate("b", scope="self").ok
    # a is rejected at the same content hash, so b's own evidence is untouched -- a rejected dependency does not
    # rewrite the dependent, which is exactly why the scope exists
    graph.add(Evidence("a", "test:node", entity_reference(a)[2], "rejected", message="hand rejected"))
    assert graph.status("b") == "approved"
    assert graph.validate("b", scope="self").ok
    deeper = graph.validate("b", scope="components")
    assert deeper.status == "rejected" and deeper.blocking == ("a",) and "a (rejected)" in deeper.message
    with pytest.raises(IncompleteEvidence) as err:
        graph.require("b", scope="components")
    assert err.value.status == "rejected" and err.value.blocking == ("a",)


def test_a_scope_names_every_entity_it_looked_at():
    graph = EvidenceGraph()
    graph.verify(Node("c", 1.0, deps=(Node("b", 1.0, deps=(Node("a", 1.0),)),)))
    report = graph.validate("c", scope="recursive")
    assert report.checked == ("c", "a", "b") and report.ok          # the entity first, then dependencies-first
    assert "3 entities" in report.to_markdown()
    assert graph.validate("c", scope="self").checked == ("c",)
    assert set(graph.validate("c", scope="full_pipeline").checked) == {"a", "b", "c"}


def test_an_unknown_scope_is_refused_instead_of_guessed():
    graph = EvidenceGraph()
    graph.verify(Node("a", 1.0))
    assert "self" in SCOPES and "runtime" in SCOPES and len(SCOPES) == 6
    with pytest.raises(ValueError, match="scope must be one of"):
        graph.validate("a", scope="whatever")
    with pytest.raises(ValueError, match="scope must be one of"):
        graph.require("a", scope="whatever")


def test_the_release_scope_holds_the_whole_graph():
    graph = EvidenceGraph()
    graph.verify(Node("a", 1.0))
    graph.verify(Node("z", -1.0))
    assert graph.validate("a", scope="self").ok
    release = graph.validate("a", scope="full_pipeline")
    assert release.status == "rejected" and release.blocking == ("z",)


def test_the_runtime_scope_wants_a_domain_an_uncertainty_and_an_operating_point():
    graph = EvidenceGraph()
    graph.verify(Node("a", 1.0, validity={"load": (0.0, 10.0)}))
    assert graph.validate("a", scope="runtime", inputs={"load": 5.0}).status == "not run"   # no uncertainty stated
    graph.add(replace(graph.evidence("a"), uncertainty=0.2))
    assert graph.validate("a", scope="runtime", inputs={"load": 5.0}).ok
    assert graph.validate("a", scope="runtime").status == "not run"                          # no operating point
    outside = graph.validate("a", scope="runtime", inputs={"load": 50.0})
    assert not outside.ok and outside.status == "outside its validity domain"
    assert "outside [0, 10]" in outside.outside[0]


def test_the_interfaces_scope_needs_the_junctions_verified_as_entities_of_their_own():
    chain = ChainSystem.uniform(3)
    graph = EvidenceGraph()
    graph.verify(chain)
    empty = graph.validate(chain.name, scope="interfaces")
    assert empty.status == "not run" and "no coupling is recorded" in empty.message
    for coupling in chain.couplings():
        graph.verify(coupling)
    assert all(is_interface_kind(ev.kind) for ev in
               (graph.evidence(c.name) for c in chain.couplings()))
    full = graph.validate(chain.name, scope="interfaces")
    assert full.ok and len(full.checked) == 4                       # the chain and its three junctions
    assert graph.children(chain.name) == [c.name for c in chain.couplings()]
    assert graph.children(chain.couplings()[0].name) == []           # nothing is built on a junction here

    graph.verify(chain.with_damage(1, 0.2))                         # the chain moved: the junctions no longer hold
    assert graph.validate(chain.name, scope="interfaces").status == "stale"


def test_a_junction_records_the_chain_it_depends_on_even_though_it_builds_its_own_evidence():
    chain = ChainSystem.uniform(2)
    graph = EvidenceGraph()
    coupling = graph.verify(chain.couplings()[0])
    assert [dep for dep, _ in coupling.dependencies] == [chain.name]
    assert coupling.dependencies[0][1] == entity_reference(chain)[2]
