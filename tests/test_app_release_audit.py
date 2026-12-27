"""Offline regressions for the published app dependency inventory."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "licensing"))
import supply_chain  # noqa: E402

LABEL = "apps/ahmed_twin/requirements.txt"
ENTRY = {
    "version": "1.2.0",
    "extras": ["surrogate"],
    "licence": "Apache-2.0",
    "source": "pypi-wheel",
    "evidence": "https://pypi.org/pypi/pinneapple/1.2.0/json",
    "wheel": "pinneapple-1.2.0-py3-none-any.whl",
    "sha256": "a" * 64,  # inert metadata fixture, not a release claim
    "smoke": "inert startup fixture",
}


@pytest.fixture
def release():
    return {"app_releases": {LABEL: copy.deepcopy(ENTRY)}}


@pytest.fixture
def requirements(tmp_path):
    p = tmp_path / "requirements.txt"
    p.write_text("pinneapple[surrogate]>=1.2.0\nfastapi\nuvicorn\n", encoding="utf-8")
    return p


def test_matching_app_release(requirements, release):
    assert supply_chain.audit_app_release(release, requirements) == []


@pytest.mark.parametrize(
    "line",
    [
        "pinneapple[surrogate]",
        "pinneapple>=1.2.0",
        "pinneapple[surrogate]>=1.1.0",
        "pinneapple[surrogate]>=1.2.0; python_version < '3.12'",
        "pinneapple[surrogate] @ https://example.invalid/pkg.whl",
        "pinneapple[surrogate]>=1.2.0\npinneapple[surrogate]>=1.2.0",
        "pinneapple[surrogate]>=1.2.0,!=1.2.0",
        "pinneapple[surrogate]>=",
        "fastapi",
    ],
)
def test_missing_or_incompatible_floor_fails(line, requirements, release):
    requirements.write_text(line + "\n", encoding="utf-8")
    assert supply_chain.audit_app_release(release, requirements)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("version", "1.1.0"),
        ("extras", []),
        ("licence", ""),
        ("source", "local"),
        ("evidence", "https://pypi.org/pypi/pinneapple/json"),
        ("wheel", "pinneapple-1.1.0-py3-none-any.whl"),
        ("wheel", {}),
        ("sha256", "a" * 63),
        ("smoke", ""),
    ],
)
def test_release_provenance_is_required(field, bad, requirements, release):
    release["app_releases"][LABEL][field] = bad
    assert supply_chain.audit_app_release(release, requirements)


def test_missing_release_or_requirements_fails(requirements):
    assert supply_chain.audit_app_release({}, requirements)
    requirements.unlink()
    assert supply_chain.audit_app_release({}, requirements)


def test_record_preserves_explicit_app_evidence(tmp_path, monkeypatch, release):
    path = tmp_path / "licences.json"
    path.write_text(json.dumps(release), encoding="utf-8")
    monkeypatch.setattr(supply_chain, "LICENCES", path)
    # The app release is deliberately not a source-tree dependency and cannot be re-read from installs.
    assert (
        supply_chain.record_licences({}, merge_previous=True)["app_releases"]
        == release["app_releases"]
    )
    assert "app_releases" not in supply_chain.record_licences({}, merge_previous=False)


def test_cli_retains_unrelated_findings_and_app_release_failure(monkeypatch, capsys):
    monkeypatch.setattr(supply_chain, "audit", lambda *_args: ["unrelated existing finding"])
    monkeypatch.setattr(supply_chain, "load", lambda _path: {})
    assert supply_chain.main(["--check", "--json"]) == 1
    problems = json.loads(capsys.readouterr().out)["problems"]
    assert "unrelated existing finding" in problems
    assert any(LABEL in problem for problem in problems)
