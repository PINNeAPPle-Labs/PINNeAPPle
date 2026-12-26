"""Replay-lineage tests stop at the metadata boundary; no CAD or solver is run."""

import hashlib
import json

import pytest

from pinneapple_design import cad_engineering as eng


class BeforeGeometry(Exception):
    """Stop at the existing selection boundary, before any geometry or computation."""


def fixture_manifest(**overrides):
    # Opaque placeholder strings, not dimensions or an executable CAD model.
    saved = {
        "version": 1,
        "kind": "water_transfer",
        "units": "mm",
        "parameters": {"bore": "locked-fixture", "label": "fixture"},
        "provenance": {"bore": "explicit", "label": "default"},
        "source_sha256": "a" * 64,
    }
    saved.update(overrides)
    return saved


@pytest.fixture
def replay_boundary(monkeypatch, tmp_path):
    planned = {"version": 1, "kind": "water_transfer", "units": "mm"}
    calls = []
    plan_calls = []

    def fake_plan(*args):
        plan_calls.append(args)
        return planned

    def fake_select(parameters, optimize, locked):
        calls.append((parameters, optimize, locked))
        raise BeforeGeometry

    monkeypatch.setattr(eng, "DEFAULTS", {"bore": None, "label": None})
    monkeypatch.setattr(eng, "plan", fake_plan)
    monkeypatch.setattr(eng, "validate", dict)
    monkeypatch.setattr(eng, "select", fake_select)
    monkeypatch.setattr(eng, "assemble", lambda *_: pytest.fail("CAD execution is out of scope"))
    monkeypatch.setattr(eng, "export", lambda *_: pytest.fail("CAD export is out of scope"))

    def replay(saved, *, invalid=False):
        planned.clear()
        planned.update(version=1, kind="water_transfer", units="mm")
        calls.clear()
        plan_calls.clear()
        raw = json.dumps(saved).encode()
        source = tmp_path / "engineering.json"
        source.write_bytes(raw)
        if invalid:
            with pytest.raises(ValueError, match="[Pp]rovenance|source_sha256|replay_lineage"):
                eng.design(replay=source)
            assert not calls and not plan_calls
            return None
        with pytest.raises(BeforeGeometry):
            eng.design(replay=source)
        # Existing replay lock, validated parameter copy, and input checksum stay unchanged.
        assert len(plan_calls) == 1
        assert calls == [(saved["parameters"], False, True)]
        assert planned["parameters"] == saved["parameters"]
        assert planned["provenance"] == {"bore": "replay", "label": "replay"}
        assert planned["source_sha256"] == hashlib.sha256(raw).hexdigest()
        return json.loads(json.dumps(planned))

    return replay


def test_first_and_repeated_replay_preserve_source_attribution(replay_boundary):
    saved = fixture_manifest()
    first = replay_boundary(saved)
    assert first["replay_lineage"] == {
        "source_sha256": saved["source_sha256"],
        "provenance": saved["provenance"],
        "source_kind": "original",
    }
    second = replay_boundary(first)
    assert second["replay_lineage"] == first["replay_lineage"]
    assert second["source_sha256"] != first["source_sha256"]


def test_other_original_attributions_and_hex_case_are_preserved(replay_boundary):
    saved = fixture_manifest(
        provenance={"bore": "llm", "label": "optimized"}, source_sha256="A" * 64
    )
    lineage = replay_boundary(saved)["replay_lineage"]
    assert lineage == {
        "source_sha256": saved["source_sha256"],
        "provenance": saved["provenance"],
        "source_kind": "original",
    }


def test_legacy_replay_does_not_invent_original_attribution(replay_boundary):
    saved = fixture_manifest(provenance={"bore": "replay", "label": "replay"})
    first = replay_boundary(saved)
    assert first["replay_lineage"] == {
        "source_sha256": saved["source_sha256"],
        "provenance": saved["provenance"],
        "source_kind": "legacy-replay",
    }
    assert replay_boundary(first)["replay_lineage"] == first["replay_lineage"]


@pytest.mark.parametrize("missing", ["source_sha256", "provenance", "both"])
def test_old_manifest_without_attribution_is_explicitly_incomplete(replay_boundary, missing):
    saved = fixture_manifest()
    for key in ("source_sha256", "provenance"):
        if missing in {key, "both"}:
            del saved[key]
    first = replay_boundary(saved)
    assert first["replay_lineage"] == {
        "source_sha256": saved.get("source_sha256"),
        "provenance": saved.get("provenance"),
        "source_kind": "incomplete",
    }
    assert replay_boundary(first)["replay_lineage"] == first["replay_lineage"]


def test_partial_reported_attribution_is_not_marked_original(replay_boundary):
    saved = fixture_manifest(provenance={"bore": "optimized"})
    first = replay_boundary(saved)
    assert first["replay_lineage"]["provenance"] == saved["provenance"]
    assert first["replay_lineage"]["source_kind"] == "incomplete"


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_sha256": "bad"},
        {"source_sha256": True},
        {"provenance": []},
        {"provenance": {"unknown": "explicit"}},
        {"provenance": {"bore": "invented"}},
        {"provenance": {"bore": []}},
        {"replay_lineage": None},
        {"replay_lineage": {}},
        {"replay_lineage": []},
    ],
)
def test_malformed_metadata_refused_before_selection(replay_boundary, overrides):
    replay_boundary(fixture_manifest(**overrides), invalid=True)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_kind": "legacy-replay"},
        {"source_sha256": "bad"},
        {"provenance": {"bore": "unknown"}},
        {"unexpected": True},
        {"source_kind": None},
    ],
)
def test_malformed_nested_lineage_refused_before_selection(replay_boundary, changes):
    prior = replay_boundary(fixture_manifest())
    prior["replay_lineage"].update(changes)
    replay_boundary(prior, invalid=True)


def test_lineage_cannot_be_attached_to_non_replay_manifest(replay_boundary):
    original = fixture_manifest()
    prior = replay_boundary(original)
    original["replay_lineage"] = prior["replay_lineage"]
    replay_boundary(original, invalid=True)

@pytest.mark.parametrize("missing", ["source_sha256", "provenance"])
def test_existing_lineage_requires_complete_current_replay_metadata(replay_boundary, missing):
    prior = replay_boundary(fixture_manifest())
    del prior[missing]
    replay_boundary(prior, invalid=True)
