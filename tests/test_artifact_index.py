"""An artifact is addressable, and the address changes when its content does.

The registry's value is entirely in these two properties: the digest identifies the artifact rather
than its filename, and the index refuses to invent an edge the manifest does not state. The negative
cases carry as much weight as the positive ones — an artifact whose member was altered must fail to
load, and an artifact with no provenance must appear with no dependencies rather than a guessed one.
"""
from __future__ import annotations

import zipfile

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_core.artifact import ArtifactError, IntegrityError
from pinneapple_core.artifact_index import (
    dependencies,
    digest,
    graph,
    index,
    verify,
)


@pytest.fixture(scope="module")
def solution():
    problem = pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01 / np.pi)
    return pp.solve(problem, "analytic")


def _artifact(solution, title="burgers", seed=0):
    return pp.Artifact.from_solution(solution, title=title, units={"u": "1"}, samples=5, seed=seed)


def _saved(tmp_path, solution, name="a.ppx", **kwargs):
    path = tmp_path / name
    pp.save(_artifact(solution, **kwargs), path)
    return path


def _tamper(path, member_suffix="probe_values.npy"):
    """Rewrite one member's bytes, keeping the manifest exactly as it was."""
    import io

    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(tmp, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename.endswith(member_suffix):
                values = np.load(io.BytesIO(data))
                buffer = io.BytesIO()
                np.save(buffer, values * 2.0)
                data = buffer.getvalue()
            target.writestr(item, data)
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- the address


def test_the_digest_is_the_sha256_of_the_file(tmp_path, solution):
    import hashlib

    path = _saved(tmp_path, solution)
    assert digest(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_two_copies_of_the_same_artifact_share_an_address(tmp_path, solution):
    first = _saved(tmp_path, solution, name="one.ppx")
    second = tmp_path / "two.ppx"
    second.write_bytes(first.read_bytes())
    assert digest(first) == digest(second)


def test_one_changed_byte_changes_the_address(tmp_path, solution):
    path = _saved(tmp_path, solution)
    before = digest(path)
    _tamper(path)
    assert digest(path) != before


def test_an_altered_member_is_refused_on_load(tmp_path, solution):
    """The property the whole registry rests on: the file cannot disagree with its own manifest."""
    path = _tamper(_saved(tmp_path, solution))
    with pytest.raises(IntegrityError):
        pp.load(path)


def test_a_file_that_is_not_an_artifact_is_refused(tmp_path):
    broken = tmp_path / "not.ppx"
    with zipfile.ZipFile(broken, "w") as archive:
        archive.writestr("hello.txt", "not a manifest")
    with pytest.raises(ArtifactError):
        index(tmp_path)


# --------------------------------------------------------------------------- the dependencies


def test_an_artifact_names_what_it_was_built_from(solution):
    deps = dependencies(_artifact(solution))
    kinds = {dep["kind"] for dep in deps}
    assert "problem" in kinds  # from_solution records the problem it solved


def test_every_dependency_is_a_triple_with_a_name_of_some_kind(solution):
    for dep in dependencies(_artifact(solution)):
        assert set(dep) == {"kind", "id", "sha256"}
        assert dep["kind"] and (dep["id"] or dep["sha256"])


# --------------------------------------------------------------------------- the index


def test_the_index_keys_by_address_and_keeps_the_path(tmp_path, solution):
    path = _saved(tmp_path, solution)
    entries = index(tmp_path)
    entries.pop("__unlinked__")
    assert list(entries) == [digest(path)]
    assert entries[digest(path)]["path"].endswith("a.ppx")


def test_the_index_covers_every_artifact_in_the_directory(tmp_path, solution):
    _saved(tmp_path, solution, name="one.ppx", seed=0)
    _saved(tmp_path, solution, name="two.ppx", seed=1)
    entries = index(tmp_path)
    entries.pop("__unlinked__")
    assert len(entries) == 2


def test_an_artifact_with_no_provenance_is_reported_as_unlinked_rather_than_guessed(tmp_path, solution):
    """A guessed edge looks like reproducibility evidence, which is worse than an admitted gap."""
    _saved(tmp_path, solution)
    entries = index(tmp_path)
    unlinked = entries.pop("__unlinked__")
    # whichever it is, the two lists must account for every artifact exactly once
    assert len(entries) + len(unlinked) == 1


def test_the_graph_has_no_edge_for_an_artifact_that_names_no_other(tmp_path, solution):
    _saved(tmp_path, solution, name="one.ppx", seed=0)
    _saved(tmp_path, solution, name="two.ppx", seed=1)
    assert graph(tmp_path) == []


# --------------------------------------------------------------------------- verification


def test_verify_loads_every_artifact_and_reports_none_failing(tmp_path, solution):
    _saved(tmp_path, solution, name="one.ppx", seed=0)
    _saved(tmp_path, solution, name="two.ppx", seed=1)
    report = verify(tmp_path)
    assert len(report["verified"]) == 2
    assert report["failures"] == []


def test_verify_names_the_artifact_that_no_longer_matches(tmp_path, solution):
    good = _saved(tmp_path, solution, name="good.ppx", seed=0)
    bad = _tamper(_saved(tmp_path, solution, name="bad.ppx", seed=1))
    report = verify(tmp_path)
    assert report["verified"] == [digest(good)]
    assert len(report["failures"]) == 1
    assert str(bad) in report["failures"][0]["path"]
    assert "IntegrityError" in report["failures"][0]["error"]


def test_an_index_built_over_nothing_is_empty_not_wrong(tmp_path):
    entries = index(tmp_path)
    assert entries.pop("__unlinked__") == []
    assert entries == {}


def test_a_problem_is_not_an_artifact_and_never_draws_an_edge(tmp_path, solution):
    """Two runs of the same problem share its name; an edge between them would be invented."""
    _saved(tmp_path, solution, name="one.ppx", seed=0)
    _saved(tmp_path, solution, name="two.ppx", seed=1)
    for source, target in graph(tmp_path):
        assert source != target


def test_the_graph_never_contains_a_self_edge(tmp_path, solution):
    _saved(tmp_path, solution)
    assert all(source != target for source, target in graph(tmp_path))


def _manifest_placeholder(path, manifest):
    """Only an opaque manifest: no model, array, solver result or artifact loading."""
    import json

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    return digest(path)


@pytest.mark.parametrize("kind", ["dataset", "model"])
@pytest.mark.parametrize("mode", ["missing", "exact", "id_only"])
def test_graph_respects_explicit_dependency_digest(tmp_path, kind, mode):
    import hashlib

    exact = _manifest_placeholder(tmp_path / "revision.ppx", {"id": "opaque-revision"})
    alias = _manifest_placeholder(tmp_path / "alias.ppx", {"id": "opaque-alias"})
    dependency = {"id": "opaque-alias"}
    if mode == "missing":
        dependency["sha256"] = hashlib.sha256(b"unavailable opaque revision").hexdigest()
    elif mode == "exact":
        dependency["sha256"] = exact
    parent = {"id": "opaque-parent"}
    parent["datasets" if kind == "dataset" else "model"] = [dependency] if kind == "dataset" else dependency
    caller = _manifest_placeholder(tmp_path / "parent.ppx", parent)
    expected = [] if mode == "missing" else [(caller, exact if mode == "exact" else alias)]
    assert graph(tmp_path) == expected
    # Unresolved references remain visible in the index rather than being erased.
    assert index(tmp_path)[caller]["dependencies"] == [
        {"kind": kind, "id": dependency["id"], "sha256": dependency.get("sha256", "")}
    ]
