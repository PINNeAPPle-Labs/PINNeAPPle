"""The capability table covers the registry, and the registry does not outgrow it silently.

The ratchet is the point. ``_INPUT_KINDS`` maps an ``input_kind`` string to a dimension and a geometry;
a new architecture that registers a new kind would otherwise be reported as ``"unknown"`` and quietly
fall out of every filtered search. ``test_every_registered_input_kind_is_classified`` fails on that,
which is the only thing keeping the table honest as models are added.
"""
from __future__ import annotations

import dataclasses

import pytest

import pinneapple as pp
from pinneapple_neural.architectures import ModelRegistry
from pinneapple_neural.architectures.capabilities import (
    Capability,
    capabilities,
    explain,
    find,
    table,
    unclassified,
)


def _registry_names() -> list[str]:
    return ModelRegistry().list()


# --------------------------------------------------------------------------- coverage


def test_the_table_covers_every_registered_model():
    assert sorted(capabilities()) == sorted(_registry_names())


def test_every_registered_input_kind_is_classified():
    """A new input kind must be given a dimension and a geometry, not fall through to 'unknown'."""
    assert unclassified() == []


def test_every_capability_is_classified():
    for cap in capabilities().values():
        assert cap.classified, f"{cap.name}: {cap.input_kind}"
        assert cap.dimensions != "unknown" and cap.geometry != "unknown"


def test_the_registry_is_not_empty():
    """A table that passes because it is empty is not evidence."""
    assert len(capabilities()) >= 50


# --------------------------------------------------------------------------- the table itself


def test_the_physics_loss_flag_matches_the_registry():
    registry = ModelRegistry()
    for name, cap in capabilities().items():
        assert cap.physics_loss == bool(registry.spec(name).supports_physics_loss), name


def test_expects_and_predicts_are_tuples_of_the_registry_values():
    registry = ModelRegistry()
    for name, cap in capabilities().items():
        assert cap.expects == tuple(registry.spec(name).expects or ()), name
        assert cap.predicts == tuple(registry.spec(name).predicts or ()), name


def test_a_pointwise_pinn_is_dimension_agnostic_and_geometric_only_through_its_points():
    cap = capabilities()["vanilla_pinn"]
    assert cap.dimensions == "1d/2d/3d"
    assert cap.geometry == "point_cloud"


def test_a_grid_operator_is_pinned_to_the_grid_it_was_built_for():
    cap = capabilities()["fno"]
    assert cap.dimensions == "1d"
    assert cap.geometry == "structured_grid"


def test_a_graph_surrogate_declares_the_mesh_graph():
    assert capabilities()["mesh_graph_net"].geometry == "mesh_graph"


def test_a_time_series_model_declares_no_geometry():
    assert capabilities()["arima"].geometry == "none"


# --------------------------------------------------------------------------- finding


def test_find_returns_sorted_names():
    matches = find(geometry="mesh_graph")
    assert matches and matches == sorted(matches)
    assert all(capabilities()[m].geometry == "mesh_graph" for m in matches)


def test_find_intersects_its_constraints_rather_than_widening_them():
    both = find(geometry="mesh_graph", physics_loss=True)
    assert set(both) <= set(find(geometry="mesh_graph"))
    assert set(both) <= set(find(physics_loss=True))


def test_find_with_no_constraint_returns_everything():
    assert sorted(find()) == sorted(_registry_names())


def test_find_never_relaxes_a_constraint_it_cannot_meet():
    assert find(geometry="not-a-geometry") == []


def test_explain_names_the_impossible_constraint():
    sentence = explain(geometry="not-a-geometry", physics_loss=True)
    assert "cannot be met" in sentence
    assert "not-a-geometry" in sentence


def test_explain_counts_the_matches_when_there_are_some():
    sentence = explain(geometry="mesh_graph")
    assert "satisfy" in sentence
    assert "mesh_graph" in sentence


def test_explain_with_no_constraint_says_so():
    assert "no constraint" in explain()


def test_find_by_family_uses_the_registry_families():
    families = set(ModelRegistry().families())
    assert families
    for family in sorted(families):
        matches = find(family=family)
        assert matches, family
        assert all(capabilities()[m].family == family for m in matches)


# --------------------------------------------------------------------------- the rows


def test_table_has_one_row_per_model_with_every_column():
    rows = table()
    assert len(rows) == len(capabilities())
    keys = {"name", "family", "input_kind", "dimensions", "geometry", "physics_loss", "expects", "predicts"}
    for row in rows:
        assert set(row) == keys
        assert row["physics_loss"] in ("yes", "no")


def test_table_is_ordered_by_family_then_name():
    rows = table()
    ordered = sorted(rows, key=lambda r: (r["family"], r["name"]))
    assert rows == ordered


# --------------------------------------------------------------------------- the namespace


def test_the_namespace_exposes_the_same_table():
    assert sorted(pp.models.capabilities()) == sorted(capabilities())


def test_the_namespace_find_and_explain_are_the_module_ones():
    assert sorted(pp.models.find(geometry="structured_grid")) == sorted(find(geometry="structured_grid"))
    assert pp.models.explain() == explain()


def test_a_capability_is_immutable():
    cap = capabilities()["fno"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cap.dimensions = "3d"


def test_capability_classified_is_false_for_an_unknown_kind():
    unknown = Capability("x", "f", "made_up", "unknown", "unknown", False, (), ())
    assert not unknown.classified
