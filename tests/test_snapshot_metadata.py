"""Passive metadata snapshot regressions; no model, fields or deployment."""

from pinneapple_systems.digital_twin.state import SystemState


def test_snapshot_nested_metadata_detaches_from_live_in_both_directions():
    state = SystemState(timestamp=1.0, metadata={"item": {"labels": ["a", {"n": 1}]}})
    snapshot = state.snapshot()
    state.metadata["item"]["labels"][1]["n"] = 2
    assert snapshot["metadata"]["item"]["labels"][1]["n"] == 1
    snapshot["metadata"]["item"]["labels"].append("b")
    assert state.metadata["item"]["labels"] == ["a", {"n": 2}]


def test_snapshot_instances_and_history_entries_are_independent():
    state = SystemState(timestamp=1.0, metadata={"item": [1]})
    first = state.snapshot()
    state.push_to_history(max_history=2)
    state.metadata["item"].append(2)
    state.push_to_history(max_history=2)
    second = state.snapshot()
    assert first["metadata"] == state.history[0]["metadata"] == {"item": [1]}
    assert second["metadata"] == state.history[1]["metadata"] == {"item": [1, 2]}
    state.history[1]["metadata"]["item"].append(3)
    assert first["metadata"] == state.history[0]["metadata"] == {"item": [1]}
    assert second["metadata"] == state.metadata == {"item": [1, 2]}
    state.push_to_history(max_history=2)
    assert [entry["metadata"] for entry in state.history] == [{"item": [1, 2, 3]}, {"item": [1, 2]}]


def test_snapshot_preserves_keys_scalar_types_and_shape():
    metadata = {"empty": {}, "values": [None, True, 1, 1.5, "x"], "run": "opaque"}
    state = SystemState(timestamp=2.0, residuals={"opaque": 1.0}, metadata=metadata)
    snapshot = state.snapshot()
    assert snapshot == {
        "timestamp": 2.0,
        "fields": {},
        "coords": {},
        "residuals": {"opaque": 1.0},
        "metadata": metadata,
    }
    assert [type(value) for value in snapshot["metadata"]["values"]] == [type(None), bool, int, float, str]
    assert snapshot["metadata"]["empty"] is not metadata["empty"]
    assert snapshot["metadata"]["values"] is not metadata["values"]
    snapshot["metadata"]["run"] = "changed"
    assert metadata["run"] == "opaque"


def test_snapshot_preserves_arbitrary_objects_and_container_subclasses():
    class Opaque:
        def __deepcopy__(self, memo):
            raise AssertionError("custom object must not be copied")

    class CustomList(list):
        def __iter__(self):
            raise AssertionError("custom container must not be traversed")

    class CustomDict(dict):
        def items(self):
            raise AssertionError("custom container must not be traversed")

    obj = Opaque()
    custom_list = CustomList([obj])
    custom_dict = CustomDict(item=obj)
    value = (obj, ["opaque tuple content"])
    state = SystemState(metadata={"nested": [obj, custom_list, custom_dict, value]})
    result = state.snapshot()["metadata"]["nested"]
    assert result is not state.metadata["nested"]
    assert result[0] is obj and result[1] is custom_list and result[2] is custom_dict and result[3] is value


def test_snapshot_handles_plain_container_cycles_and_shared_values():
    metadata = {}
    values = [metadata]
    metadata.update({"root": metadata, "a": values, "b": values})
    copy = SystemState(metadata=metadata).snapshot()["metadata"]
    assert copy is not metadata
    assert copy["root"] is copy
    assert copy["a"] is copy["b"] and copy["a"] is not values
    assert copy["a"][0] is copy


def test_snapshot_detaches_deep_plain_containers_without_recursion():
    deepest = []
    root = deepest
    for _ in range(1500):
        child = []
        deepest.append(child)
        deepest = child
    copy = SystemState(metadata={"root": root}).snapshot()["metadata"]["root"]
    current = root
    while current:
        assert copy is not current
        copy, current = copy[0], current[0]
    assert copy == [] and copy is not current


def test_scalar_only_metadata_and_top_level_copy_are_unchanged():
    metadata = {"label": "opaque", "count": 1, "active": False, "none": None}
    state = SystemState(metadata=metadata)
    result = state.snapshot()["metadata"]
    assert result == metadata and result is not metadata
    result["extra"] = 2
    assert "extra" not in metadata
    state.metadata["count"] = 3
    assert result["count"] == 1


def test_snapshot_does_not_rehash_custom_metadata_keys():
    class OpaqueKey:
        can_hash = True

        def __hash__(self):
            if not self.can_hash:
                raise AssertionError("custom key must not be rehashed")
            return 1

    key = OpaqueKey()
    opaque_value = ["opaque"]
    nested = {key: opaque_value, "plain": [1]}
    key.can_hash = False
    snapshot = SystemState(metadata={"nested": nested}).snapshot()["metadata"]["nested"]
    assert snapshot is nested
    assert next(iter(snapshot)) is key
    assert next(iter(snapshot.values())) is opaque_value
    assert snapshot["plain"] is nested["plain"]


def _collision_metadata():
    class OpaqueKey:
        comparison_allowed = True

        def __hash__(self):
            return hash("plain")

        def __eq__(self, other):
            if not self.comparison_allowed:
                raise RuntimeError("opaque key comparison")
            return False

    key = OpaqueKey()
    opaque_value = ["opaque"]
    plain_value = [1]
    metadata = {key: opaque_value, "plain": plain_value}
    key.comparison_allowed = False
    return metadata, key, opaque_value, plain_value


def test_snapshot_mixed_top_level_dict_does_not_compare_opaque_key():
    metadata, key, opaque_value, plain_value = _collision_metadata()
    snapshot = SystemState(metadata=metadata).snapshot()["metadata"]
    assert snapshot is not metadata
    assert list(snapshot)[0] is key
    assert list(snapshot.values())[0] is opaque_value
    assert list(snapshot.values())[1] is plain_value


def test_snapshot_nested_mixed_dict_is_opaque_and_sibling_detaches():
    metadata, key, opaque_value, plain_value = _collision_metadata()
    sibling = ["plain"]
    state = SystemState(metadata={"nested": metadata, "sibling": sibling})
    snapshot = state.snapshot()["metadata"]
    assert snapshot["nested"] is metadata
    assert list(snapshot["nested"])[0] is key
    assert list(snapshot["nested"].values())[0] is opaque_value
    assert list(snapshot["nested"].values())[1] is plain_value
    assert snapshot["sibling"] == sibling and snapshot["sibling"] is not sibling
