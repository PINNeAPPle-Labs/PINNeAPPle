"""Which geometry each sample belongs to, when the samples do not share one."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_data.geometry_identity import (
    KINDS,
    GeometryIdentity,
    VariableMeshDataset,
)

PLATE_A = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
PLATE_B = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])


def _a() -> GeometryIdentity:
    return GeometryIdentity.from_points(PLATE_A, name="plate_a")


def _b() -> GeometryIdentity:
    return GeometryIdentity.from_points(PLATE_B, name="plate_b")


# -- the identity ------------------------------------------------------------
def test_an_identity_needs_a_name():
    with pytest.raises(ValueError, match="needs a name"):
        GeometryIdentity(name="", digest="abc")


def test_an_identity_needs_a_digest():
    with pytest.raises(ValueError, match="has no digest"):
        GeometryIdentity(name="plate", digest="")


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind must be one of"):
        GeometryIdentity(name="plate", digest="abc", kind="vibes")


def test_the_kinds_are_the_ones_the_module_documents():
    assert KINDS == ("mesh", "cad", "parametric", "analytic")


def test_an_identity_from_points_records_the_dimension_and_a_digest():
    identity = _a()
    assert identity.name == "plate_a"
    assert identity.dimension == 2
    assert len(identity.digest) == 64


def test_points_must_be_a_two_dimensional_array():
    with pytest.raises(ValueError, match="must be"):
        GeometryIdentity.from_points([0.0, 1.0], name="plate")


def test_an_empty_shape_has_no_identity():
    with pytest.raises(ValueError, match="needs coordinates"):
        GeometryIdentity.from_points(np.zeros((0, 2)), name="plate")


def test_the_same_shape_digests_the_same_way_twice():
    assert _a().digest == _a().digest


def test_two_different_shapes_digest_differently():
    assert _a().digest != _b().digest


def test_a_re_export_of_the_same_shape_digests_the_same_way():
    # a CAD re-export differs in the last bits of a coordinate; the digest rounds them away
    jittered = PLATE_A + 1e-13
    assert GeometryIdentity.from_points(jittered, name="plate_a").digest == _a().digest


def test_a_real_change_of_shape_changes_the_digest():
    moved = PLATE_A.copy()
    moved[1, 0] += 1e-3
    assert GeometryIdentity.from_points(moved, name="plate_a").digest != _a().digest


def test_an_identity_can_be_taken_from_an_object_that_carries_coordinates():
    from pinneapple_core.mesh import Mesh

    mesh = Mesh(PLATE_A, np.array([[0, 1, 2]]))
    identity = GeometryIdentity.of(mesh, name="plate_a")
    assert identity.digest == _a().digest
    assert identity.dimension == 2


def test_an_object_with_no_coordinates_is_refused():
    class Nothing:
        pass

    with pytest.raises(TypeError, match="carries no points or vertices"):
        GeometryIdentity.of(Nothing())


def test_an_identity_describes_itself():
    text = _a().describe()
    assert text.startswith("plate_a (mesh, 2-D, ")
    assert _a().digest[:12] in text


# -- the dataset -------------------------------------------------------------
def test_a_dataset_with_no_sample_is_refused():
    with pytest.raises(ValueError, match="no sample"):
        VariableMeshDataset(())


def test_the_geometry_ids_are_in_sample_order():
    data = VariableMeshDataset((_a(), _a(), _b()))
    assert data.geometry_ids() == ("plate_a", "plate_a", "plate_b")
    assert len(data) == 3


def test_the_groups_are_the_sample_indices_per_geometry():
    data = VariableMeshDataset((_a(), _b(), _a()))
    assert data.groups() == {"plate_a": [0, 2], "plate_b": [1]}


def test_a_subset_keeps_the_identities_of_the_samples_it_keeps():
    data = VariableMeshDataset((_a(), _b(), _a()), fields=("u",))
    picked = data.subset([0, 2])
    assert picked.geometry_ids() == ("plate_a", "plate_a")
    assert picked.fields == ("u",)


def test_a_dataset_over_one_shape_is_not_variable():
    assert VariableMeshDataset((_a(), _a())).variable is False
    assert VariableMeshDataset((_a(), _b())).variable is True


def test_a_dataset_describes_itself():
    assert VariableMeshDataset((_a(), _b())).describe() == "2 sample(s) over 2 geometry(ies)"
    assert VariableMeshDataset((_a(), _a())).describe().endswith(", all the same shape")


# -- the check ---------------------------------------------------------------
def test_a_consistent_association_passes_the_check():
    assert VariableMeshDataset((_a(), _a(), _b())).check() == []


def test_one_name_over_two_shapes_is_reported():
    # the same name for two different shapes is how a split by name leaks
    data = VariableMeshDataset((_a(), GeometryIdentity.from_points(PLATE_B, name="plate_a")))
    problems = data.check()
    assert len(problems) == 1
    assert "2 different shapes" in problems[0]


def test_one_shape_under_two_names_is_reported():
    data = VariableMeshDataset((_a(), GeometryIdentity.from_points(PLATE_A, name="plate_other")))
    problems = data.check()
    assert len(problems) == 1
    assert "filed under 2 names" in problems[0]


# -- composing with the leakage audit ---------------------------------------
def test_the_geometry_ids_are_the_split_key_the_leakage_audit_wants():
    from pinneapple_data.leakage import audit, split

    data = VariableMeshDataset((_a(), _a(), _b(), _b()))
    rows = [{"geometry_id": name, "sample": index} for index, name in enumerate(data.geometry_ids())]
    train, test = split(rows, by="geometry_id", fraction=0.5, seed=0)
    assert train and test
    assert audit(train, test, by="geometry_id") == [], "a whole-group split must leave no geometry on both sides"


# -- the namespace -----------------------------------------------------------
def test_the_dataset_namespace_reaches_the_association():
    import pinneapple as pp

    assert pp.dataset.GeometryIdentity is GeometryIdentity
    assert pp.dataset.VariableMeshDataset is VariableMeshDataset
    data = pp.dataset.VariableMeshDataset((_a(), _b()))
    assert data.geometry_ids() == ("plate_a", "plate_b")
