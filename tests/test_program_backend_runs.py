"""The recorded backend runs are a record, so they have to stay consistent with what they claim.

``docs/program/backend_runs.json`` is what phase 07 of the 44-phase program rests on: three backends run end to end
and recorded with their output. A record that says "converged" without a version and a field is not evidence, and one
that says "blocked" without the environment report's own words is a shrug. These tests hold both ends.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "docs" / "program" / "backend_runs.json"
BACKENDS = ("openfoam", "calculix", "fenicsx")


@pytest.fixture(scope="module")
def record() -> dict:
    if not RECORD.is_file():
        pytest.skip(f"{RECORD} has not been generated (python scripts/program/backend_runs.py)")
    return json.loads(RECORD.read_text(encoding="utf-8"))


def test_the_record_covers_the_three_backends_the_phase_names(record):
    assert [run["backend"] for run in record["runs"]] == list(BACKENDS)


def test_a_converged_run_carries_a_version_and_a_field(record):
    for run in record["runs"]:
        if run["status"] != "converged":
            continue
        assert run.get("version"), f"{run['backend']} converged without a version"
        assert run.get("fields"), f"{run['backend']} converged without a field"
        assert all(isinstance(shape, list) and shape for shape in run["fields"].values())
        assert run.get("provenance", {}).get("status") == "converged"


def test_a_blocked_run_says_what_is_missing_in_the_probes_own_words(record):
    for run in record["runs"]:
        if run["status"] != "blocked":
            continue
        assert run.get("why"), f"{run['backend']} is blocked with no reason"
        assert run["environment"]["requirements"], "a blocked run keeps the probe that blocked it"
        assert not run.get("fields"), "a blocked backend must not carry numbers"


def test_a_failed_run_keeps_the_error_and_no_fields(record):
    for run in record["runs"]:
        if run["status"] != "failed":
            continue
        assert run.get("error")
        assert not run.get("scalars"), "a failed run must not carry numbers"


def test_every_run_kept_the_environment_probe_it_started_from(record):
    for run in record["runs"]:
        assert run["environment"]["requirements"]
        assert isinstance(run["environment"]["ok"], bool)


def test_the_record_names_the_machine_and_the_day(record):
    assert record["generated_on"] and record["machine"] and record["python"]


def test_a_backend_that_is_not_there_is_recorded_blocked_and_never_as_a_run(monkeypatch, tmp_path):
    """The second half of the phase: a missing backend is BLOCKED with the probe's words, not a simulated number."""
    from pinneapple_simulation.external_solvers.calculix import runner

    monkeypatch.setattr(runner, "ccx_executable", lambda: None)
    monkeypatch.setattr(runner, "docker_available", lambda: False)
    monkeypatch.setenv("PINNEAPPLE_CCX", str(tmp_path / "no-such-ccx"))

    import importlib.util

    spec = importlib.util.spec_from_file_location("_backend_runs", ROOT / "scripts" / "program" / "backend_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    record = module.run_one("calculix")
    assert record["status"] == "blocked"
    assert record["why"] and "CalculiX" in record["why"]
    assert not record.get("fields") and not record.get("scalars")
    assert record["environment"]["ok"] is False
