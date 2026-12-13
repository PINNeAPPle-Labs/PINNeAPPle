"""The 44-phase status file is only worth having if it can refuse a dishonest entry.

Every test here fails the assertion, not the arithmetic: a phase that says ``complete`` while a
criterion is unverified, or while its dependency has not started, must be rejected by
``scripts/program_status.py --check``. The real file is checked too, so this test is also the gate
that keeps ``docs/program/status.json`` parseable and its dependency graph acyclic.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "program_status.py"
STATUS = ROOT / "docs" / "program" / "status.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("program_status", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


program_status = _load_module()


def _document(**overrides) -> dict:
    """A two-phase document that is valid, so a test can break exactly one thing."""
    base = {
        "schema": program_status.SCHEMA,
        "phases": [
            {
                "id": "01",
                "title": "first",
                "status": "complete",
                "dependencies": [],
                "acceptance": [{"criterion": "done", "verified": True, "evidence": "tests/test_x.py::test_y"}],
                "remaining": [],
                "blockers": [],
                "next_actions": [],
            },
            {
                "id": "02",
                "title": "second",
                "status": "in_progress",
                "dependencies": ["01"],
                "acceptance": [{"criterion": "not yet", "verified": False, "evidence": ""}],
                "remaining": ["the work"],
                "blockers": [],
                "next_actions": [],
            },
        ],
    }
    base.update(overrides)
    return base


def _phases(document: dict) -> dict:
    return {p["id"]: p for p in document["phases"]}


def test_the_real_status_file_is_valid():
    document = program_status.load(STATUS)
    problems = program_status.check(document)
    assert problems == [], "\n".join(problems)


def test_the_real_status_file_covers_the_44_phases():
    document = program_status.load(STATUS)
    ids = [p["id"] for p in document["phases"]]
    assert ids == list(program_status.PHASE_IDS)


def test_a_valid_document_has_no_problem_apart_from_the_missing_phases():
    # The fixture only has 01 and 02, so the only acceptable complaints are the 42 absent ids.
    problems = [p for p in program_status.check(_document()) if "phases missing" not in p]
    assert problems == []


def test_complete_with_an_unverified_criterion_is_rejected():
    document = _document()
    _phases(document)["01"]["acceptance"].append({"criterion": "later", "verified": False, "evidence": ""})
    problems = program_status.check(document)
    assert any("claims complete" in p for p in problems)


def test_complete_on_top_of_a_dependency_that_has_not_started_is_rejected():
    document = _document()
    _phases(document)["01"]["dependencies"] = ["02"]
    _phases(document)["02"]["status"] = "not_started"
    problems = program_status.check(document)
    assert any("complete while dependency 02 is not_started" in p for p in problems)


def test_verified_criterion_without_evidence_is_rejected():
    document = _document()
    _phases(document)["01"]["acceptance"][0]["evidence"] = ""
    problems = program_status.check(document)
    assert any("verified without evidence" in p for p in problems)


def test_partially_complete_with_nothing_verified_is_rejected():
    document = _document()
    _phases(document)["02"]["status"] = "partially_complete"
    problems = program_status.check(document)
    assert any("partially complete with no verified criterion" in p for p in problems)


def test_not_started_with_a_verified_criterion_is_rejected():
    document = _document()
    _phases(document)["01"]["status"] = "not_started"
    problems = program_status.check(document)
    assert any("claims not_started" in p for p in problems)


def test_a_dependency_cycle_is_reported_with_the_loop():
    document = _document()
    _phases(document)["01"]["dependencies"] = ["02"]
    problems = program_status.check(document)
    assert any("dependency cycle" in p for p in problems)


def test_a_dangling_dependency_is_rejected():
    document = _document()
    _phases(document)["02"]["dependencies"] = ["99"]
    problems = program_status.check(document)
    assert any("depends on 99" in p for p in problems)


def test_self_dependency_is_rejected():
    document = _document()
    _phases(document)["01"]["dependencies"] = ["01"]
    problems = program_status.check(document)
    assert any("depends on itself" in p for p in problems)


def test_an_unknown_status_is_rejected():
    document = _document()
    _phases(document)["02"]["status"] = "almost"
    problems = program_status.check(document)
    assert any("is not one of" in p for p in problems)


def test_progress_is_criteria_weighted_not_phase_weighted():
    document = _document()
    _phases(document)["02"]["acceptance"] = [{"criterion": f"c{i}", "verified": False, "evidence": ""} for i in range(9)]
    # one verified criterion out of ten recorded, although one of the two phases is complete
    assert program_status.overall(document) == pytest.approx(0.1)


def test_unblocked_is_a_phase_whose_dependencies_are_moving():
    document = _document()
    ready = {p["id"] for p in program_status.unblocked(document)}
    # 01 is complete, 02 is already in flight, so nothing new can start
    assert ready == set()
    _phases(document)["02"]["status"] = "not_started"
    assert {p["id"] for p in program_status.unblocked(document)} == {"02"}


def test_cli_check_exits_zero_on_the_real_file(capsys):
    assert program_status.main(["--check"]) == 0
    assert "STATUS OK" in capsys.readouterr().out


def test_cli_check_exits_one_on_a_broken_file(tmp_path, capsys):
    broken = tmp_path / "status.json"
    document = _document()
    _phases(document)["01"]["acceptance"].append({"criterion": "later", "verified": False, "evidence": ""})
    broken.write_text(json.dumps(document), encoding="utf-8")
    assert program_status.main(["--path", str(broken), "--check"]) == 1
    assert "STATUS INVALID" in capsys.readouterr().out


def test_a_tests_field_that_is_a_list_is_refused_because_the_report_sums_it():
    # a list of file names validated fine and summed to zero in the PDF, so the schema is checked here
    document = _document()
    document["phases"][0]["tests"] = ["tests/test_x.py (3)"]
    problems = program_status.check(document)
    assert any("must be a dict of counts" in str(p) for p in problems)


def test_a_tests_field_without_its_counts_is_refused():
    document = _document()
    document["phases"][0]["tests"] = {"executed": 3}
    problems = program_status.check(document)
    assert any("missing passed" in str(p) for p in problems)


def test_a_tests_field_that_passed_more_than_it_executed_is_refused():
    document = _document()
    document["phases"][0]["tests"] = {"executed": 3, "passed": 5}
    problems = program_status.check(document)
    assert any("passed more than were executed" in str(p) for p in problems)


def test_a_well_formed_tests_field_is_accepted():
    document = _document()
    document["phases"][0]["tests"] = {"executed": 5, "passed": 5, "failed": 0, "skipped": 0}
    assert not [p for p in program_status.check(document) if "tests" in str(p)]


def test_a_duplicated_acceptance_criterion_is_refused():
    # a duplicate inflates the denominator and lets a phase look further along than it is
    document = _document()
    document["phases"][0]["acceptance"] = [
        {"criterion": "done", "verified": True, "evidence": "tests/test_x.py::test_y"},
        {"criterion": "done", "verified": False, "evidence": ""},
    ]
    problems = program_status.check(document)
    assert any("recorded twice" in str(p) for p in problems)
