"""Artifact graph resolution uses content identity, not arbitrary revision order."""

from __future__ import annotations

import json
import zipfile

import pytest

from pinneapple_core.artifact_index import digest, graph, index


def _manifest(path, content):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(content))
    return digest(path)


@pytest.mark.parametrize("kind", ["dataset", "model"])
@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_id_has_no_graph_edge(tmp_path, kind, reverse):
    names = ("a.ppx", "b.ppx") if not reverse else ("b.ppx", "a.ppx")
    first = _manifest(tmp_path / names[0], {"id": "opaque", "title": "first"})
    second = _manifest(tmp_path / names[1], {"id": "opaque", "title": "second"})
    assert first != second
    dep = {"id": "opaque"}
    parent = {"datasets": [dep]} if kind == "dataset" else {"model": dep}
    caller = _manifest(tmp_path / "caller.ppx", parent)

    entries = index(tmp_path)
    assert first in entries and second in entries
    assert entries[caller]["dependencies"] == [{"kind": kind, "id": "opaque", "sha256": ""}]
    assert graph(tmp_path) == []


@pytest.mark.parametrize("kind", ["dataset", "model"])
@pytest.mark.parametrize("mode", ["unique", "copies", "missing", "exact", "exact_missing"])
def test_id_resolution_controls(tmp_path, kind, mode):
    target = _manifest(tmp_path / "a.ppx", {"id": "opaque", "title": "first"})
    if mode == "copies":
        (tmp_path / "b.ppx").write_bytes((tmp_path / "a.ppx").read_bytes())
    elif mode in {"exact", "exact_missing"}:
        other = _manifest(tmp_path / "b.ppx", {"id": "opaque", "title": "second"})
        assert other != target

    dep = {"id": "absent" if mode == "missing" else "opaque"}
    if mode == "exact":
        dep["sha256"] = target
    elif mode == "exact_missing":
        dep["sha256"] = "0" * 64
    parent = {"datasets": [dep]} if kind == "dataset" else {"model": dep}
    caller = _manifest(tmp_path / "caller.ppx", parent)

    entries = index(tmp_path)
    if mode == "copies":
        assert set(entries) == {target, caller, "__unlinked__"}
    assert entries[caller]["dependencies"] == [
        {"kind": kind, "id": dep["id"], "sha256": dep.get("sha256", "")}
    ]
    expected = [] if mode in {"missing", "exact_missing"} else [(caller, target)]
    assert graph(tmp_path) == expected


@pytest.mark.parametrize("kind", ["dataset", "model"])
def test_id_only_self_edge_is_omitted(tmp_path, kind):
    dep = {"id": "self"}
    parent = {"id": "self"}
    parent.update({"datasets": [dep]} if kind == "dataset" else {"model": dep})
    caller = _manifest(tmp_path / "caller.ppx", parent)

    assert index(tmp_path)[caller]["dependencies"] == [{"kind": kind, "id": "self", "sha256": ""}]
    assert graph(tmp_path) == []


@pytest.mark.parametrize("explicit", [False, True])
def test_unrelated_kind_never_resolves(tmp_path, explicit):
    target = _manifest(tmp_path / "a.ppx", {"id": "opaque"})
    dep = {"id": "opaque"}
    if explicit:
        dep["sha256"] = target
    caller = _manifest(tmp_path / "caller.ppx", {"problem": dep})

    assert index(tmp_path)[caller]["dependencies"] == [
        {"kind": "problem", "id": "opaque", "sha256": dep.get("sha256", "")}
    ]
    assert graph(tmp_path) == []
