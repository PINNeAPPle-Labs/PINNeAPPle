"""The automation MVP (#1837): idempotency, determinism, retries, recorded failures and approval points.

The tests drive the runner with small pipelines of their own for the mechanics (they must be exact about attempts,
keys and statuses) and the real plate job once for the end-to-end claim.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import pytest

from pinneapple_industrial import automation as au


def _sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _clean(*folders: str) -> None:
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)


# --------------------------------------------------------------------------- mechanics of the runner
def _counting_step(name: str, calls: list, value: int = 1) -> au.Step:
    def fn(ctx: au.Context) -> dict:
        calls.append(name)
        return {"value": value, "inputs": ctx.inputs["x"]}
    return au.Step(name, fn)


def test_a_cached_step_does_not_call_the_solver_again(tmp_path):
    """Idempotency, measured: the second run makes zero calls and returns the stored artefact."""
    calls: list[str] = []
    pipeline = au.Pipeline("tiny", (_counting_step("a", calls), _counting_step("b", calls, 2)))
    folder = str(tmp_path / "run")
    first = au.run_pipeline(pipeline, {"x": 1}, out=folder)
    assert first.status == "done" and calls == ["a", "b"]
    assert [s.status for s in first.steps] == ["ok", "ok"]

    second = au.run_pipeline(pipeline, {"x": 1}, out=folder)
    assert calls == ["a", "b"], "a cached run must not evaluate anything"
    assert [s.status for s in second.steps] == ["cached", "cached"]
    assert [s.calls for s in second.steps] == [0, 0]
    assert second.artifact("b") == {"value": 2, "inputs": 1}


def test_a_changed_input_changes_the_key_and_recomputes(tmp_path):
    calls: list[str] = []
    pipeline = au.Pipeline("tiny", (_counting_step("a", calls),))
    folder = str(tmp_path / "run")
    au.run_pipeline(pipeline, {"x": 1}, out=folder)
    au.run_pipeline(pipeline, {"x": 2}, out=folder)
    assert calls == ["a", "a"]
    keys = {p for p in os.listdir(os.path.join(folder, "artifacts"))}
    assert len(keys) == 2


def test_a_failed_step_is_recorded_and_the_rest_is_skipped(tmp_path):
    def boom(_ctx):
        raise au.StepFailure("the geometry template refused the design: fin overlap")

    steps = (_counting_step("a", []), au.Step("b", boom), _counting_step("c", []))
    run = au.run_pipeline(au.Pipeline("tiny", steps), {"x": 1}, out=str(tmp_path / "run"))
    assert run.status == "failed"
    assert run.record("b").status == "failed"
    assert "refused the design" in run.record("b").reason
    assert run.record("c").status == "skipped"
    assert any("b:" in r for r in run.reasons)
    # the run is persisted with the same reasons, so a later process can read where it stopped
    saved = json.load(open(os.path.join(run.folder, "run.json")))
    assert saved["status"] == "failed"
    assert [s["status"] for s in saved["steps"]] == ["ok", "failed", "skipped"]


def test_only_a_transient_failure_is_retried_and_the_attempts_are_counted(tmp_path):
    attempts = {"n": 0}

    def flaky(_ctx):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise au.TransientFailure(f"lock held, attempt {attempts['n']}")
        return {"value": 7}

    run = au.run_pipeline(au.Pipeline("tiny", (au.Step("a", flaky, retries=2),)), {"x": 1},
                          out=str(tmp_path / "run"))
    assert run.status == "done" and run.record("a").attempts == 3 and run.artifact("a")["value"] == 7

    def permanent(_ctx):
        raise ValueError("a bug, not a lock")

    run = au.run_pipeline(au.Pipeline("tiny2", (au.Step("a", permanent, retries=5),)), {"x": 1},
                          out=str(tmp_path / "run2"))
    assert run.status == "failed" and run.record("a").attempts == 1      # not retried
    assert "a bug" in run.record("a").reason

    def always(_ctx):
        raise au.TransientFailure("still locked")

    run = au.run_pipeline(au.Pipeline("tiny3", (au.Step("a", always, retries=2),)), {"x": 1},
                          out=str(tmp_path / "run3"))
    assert run.status == "failed" and run.record("a").attempts == 3      # the first try plus two retries


def test_an_approval_point_stops_the_run_and_a_signature_resumes_it(tmp_path):
    calls: list[str] = []
    steps = (_counting_step("a", calls),
             au.Step("sign", _counting_step("sign", calls).fn, requires=("a",), approval="approver"))
    pipeline = au.Pipeline("tiny", steps)
    folder = str(tmp_path / "run")
    first = au.run_pipeline(pipeline, {"x": 1}, out=folder)
    assert first.status == "awaiting_approval" and calls == ["a"]
    assert first.record("sign").status == "awaiting_approval"
    # nothing past the gate ran, and re-running without a signature does not run it either
    assert au.run_pipeline(pipeline, {"x": 1}, out=folder).status == "awaiting_approval"
    assert calls == ["a"]

    au.approve(folder, "sign", role=au.APPROVER, user="head of engineering", note="read the data")
    done = au.run_pipeline(pipeline, {"x": 1}, out=folder)
    assert done.status == "done" and calls == ["a", "sign"]
    assert done.record("a").status == "cached"


def test_a_refusal_ends_the_run_and_says_who_refused_it(tmp_path):
    steps = (_counting_step("a", []), au.Step("sign", _counting_step("sign", []).fn, approval="approver"))
    folder = str(tmp_path / "run")
    au.run_pipeline(au.Pipeline("tiny", steps), {"x": 1}, out=folder)
    au.refuse(folder, "sign", role=au.APPROVER, user="head of engineering", note="the model is not good enough")
    run = au.run_pipeline(au.Pipeline("tiny", steps), {"x": 1}, out=folder)
    assert run.status == "rejected"
    assert "head of engineering" in run.record("sign").reason
    assert "not good enough" in run.record("sign").reason


def test_a_role_that_may_not_sign_or_start_is_refused(tmp_path):
    folder = str(tmp_path / "run")
    with pytest.raises(PermissionError):
        au.approve(folder, "sign", role="viewer", user="someone")
    pipeline = au.Pipeline("tiny", (_counting_step("a", []),))
    with pytest.raises(PermissionError):
        au.run_pipeline(pipeline, {"x": 1}, out=folder, actor=au.VIEWER)
    # an engineer may start a run, but a signature that is not the required role is not accepted
    steps = (_counting_step("a", []), au.Step("sign", _counting_step("sign", []).fn, approval="approver"))
    au.run_pipeline(au.Pipeline("tiny2", steps), {"x": 1}, out=folder)
    au.approve(folder, "sign", role=au.ENGINEER, user="an engineer")      # the store accepts the record ...
    run = au.run_pipeline(au.Pipeline("tiny2", steps), {"x": 1}, out=folder)
    assert run.status == "rejected"                                      # ... the pipeline does not
    assert "not a signature this pipeline accepts" in run.record("sign").reason


def test_a_cancelled_run_keeps_what_it_finished(tmp_path):
    calls: list[str] = []
    pipeline = au.Pipeline("tiny", (_counting_step("a", calls), _counting_step("b", calls)))
    folder = str(tmp_path / "run")
    state = {"stop": False}
    run = au.run_pipeline(pipeline, {"x": 1}, out=folder, should_cancel=lambda: state["stop"])
    assert run.status == "done"
    state["stop"] = False

    # cancel before the second step by flipping the flag from the progress hook of the first
    def progress(record):
        if record.name == "a":
            state["stop"] = True

    calls.clear()
    folder2 = str(tmp_path / "run2")
    run = au.run_pipeline(pipeline, {"x": 1}, out=folder2, should_cancel=lambda: state["stop"],
                          progress=progress)
    assert run.status == "cancelled"
    assert run.record("a").status == "ok" and run.record("b").status == "cancelled"
    assert calls == ["a"]
    # resuming after the cancellation reuses the finished step
    state["stop"] = False
    run = au.run_pipeline(pipeline, {"x": 1}, out=folder2, should_cancel=lambda: state["stop"])
    assert run.status == "done" and calls == ["a", "b"]


def test_an_optional_step_fails_without_stopping_the_chain(tmp_path):
    def boom(_ctx):
        raise au.StepFailure("a diagnostic that is allowed to fail")

    steps = (au.Step("a", boom, optional=True), _counting_step("b", []))
    run = au.run_pipeline(au.Pipeline("tiny", steps), {"x": 1}, out=str(tmp_path / "run"))
    assert run.status == "done"
    assert run.record("a").status == "failed (optional)" and run.record("b").status == "ok"


def test_the_journal_records_every_event_in_order(tmp_path):
    folder = str(tmp_path / "run")
    au.run_pipeline(au.Pipeline("tiny", (_counting_step("a", []),)), {"x": 1}, out=folder)
    events = [json.loads(line)["event"] for line in open(os.path.join(folder, "journal.jsonl"))]
    assert events[0] == "run_start" and events[-1] == "run_end"
    assert "ok" in events


# --------------------------------------------------------------------------- the real job
@pytest.fixture(scope="module")
def job(tmp_path_factory):
    """The whole pipeline on the plate job once: CAD -> mesh -> solve -> dataset -> model -> approval -> report."""
    folder = str(tmp_path_factory.mktemp("automation"))
    inputs = {**au.default_inputs(), "n_doe": 8, "cells_per_axis": 16}
    first = au.run_pipeline(au.plate_pipeline(), inputs, out=folder, log=lambda _m: None)
    assert first.status == "awaiting_approval"
    au.approve(folder, "report", role=au.APPROVER, user="head of engineering", note="checked the campaign")
    run = au.run_pipeline(au.plate_pipeline(), inputs, out=folder, log=lambda _m: None)
    return folder, inputs, first, run


def test_every_step_of_the_job_ran_and_in_order(job):
    folder, _inputs, first, run = job
    assert run.status == "done", run.summary()
    assert [s.name for s in run.steps] == ["contract", "cad", "mesh", "solve", "dataset", "model", "report"]
    assert all(s.ok for s in run.steps)
    assert first.record("report").status == "awaiting_approval"


def test_the_job_records_what_each_step_measured(job):
    _folder, inputs, _first, run = job
    contract = run.artifact("contract")
    assert contract["inputs"] and contract["outputs"] and contract["failure_modes"]
    assert contract["label"] == "MVP" and contract["validated"] is False

    cad = run.artifact("cad")
    assert cad["box_inside_template"] is True
    assert cad["metrics"]["volume_m3_exact"] > 0 and cad["metrics"]["min_feature_m"] > 0
    assert cad["status"] in ("parameters only", "built")

    mesh = run.artifact("mesh")
    assert mesh["cells_per_axis"] in {row["n"] for row in mesh["levels"]}
    assert mesh["gci"]["p"] > 0
    assert mesh["choice"]["error"] <= inputs["gci_tolerance"] or "finest" in mesh["choice"].get("note", "")

    solve = run.artifact("solve")
    assert solve["n_ok"] == inputs["n_doe"] and solve["n"] == inputs["n_doe"]
    assert all(d["ok"] for d in solve["designs"])
    assert all(d["cost_s"] >= 0 for d in solve["designs"])

    data = run.artifact("dataset")
    assert data["digest"].startswith("sha256:")
    assert data["split"]["train"] and data["split"]["extrapolation"]

    model = run.artifact("model")
    assert model["selection"]["choice"]["peak_rise"] in ("gp", "mlp_ensemble", "quadratic")
    assert all(row["cv_rel_rmse"] is not None for row in model["families"])


def test_the_report_is_signed_labelled_and_limited(job):
    folder, _inputs, _first, run = job
    report = json.load(open(os.path.join(folder, "report.json")))
    assert report["label"] == "MVP" and report["validated"] is False
    assert report["approval"]["role"] == "approver" and report["approval"]["user"] == "head of engineering"
    assert len(report["limitations"]) >= 5
    assert report["digest"] == au.digest({k: v for k, v in report.items() if k != "digest"})
    assert run.artifact("report")["digest"] == report["digest"]
    text = open(os.path.join(folder, "report.md")).read()
    assert "validated against a measurement or plant data: `False`" in text
    assert "## 7. Limitations" in text


def test_the_job_is_idempotent_and_deterministic(job, tmp_path):
    """The same inputs into the same folder recompute nothing and leave the report byte-identical; the same inputs
    into a fresh folder reproduce the same dataset digest and the same report bytes."""
    folder, inputs, _first, first_done = job
    report_before = _sha(os.path.join(folder, "report.json"))
    again = au.run_pipeline(au.plate_pipeline(), inputs, out=folder, log=lambda _m: None)
    assert again.status == "done"
    assert [s.status for s in again.steps] == ["cached"] * 7
    assert [s.calls for s in again.steps] == [0] * 7
    assert _sha(os.path.join(folder, "report.json")) == report_before

    fresh = str(tmp_path / "fresh")
    au.run_pipeline(au.plate_pipeline(), inputs, out=fresh, log=lambda _m: None)
    au.approve(fresh, "report", role=au.APPROVER, user="head of engineering", note="checked the campaign")
    rerun = au.run_pipeline(au.plate_pipeline(), inputs, out=fresh, log=lambda _m: None)
    assert rerun.status == "done"
    assert _sha(os.path.join(fresh, "report.json")) == report_before
    assert (json.load(open(os.path.join(fresh, "report.json")))["dataset"]["digest"]
            == json.load(open(os.path.join(folder, "report.json")))["dataset"]["digest"])
    assert first_done.artifact("dataset")["digest"] == rerun.artifact("dataset")["digest"]


def test_a_design_the_geometry_refuses_stops_the_chain_with_its_reason(tmp_path):
    """The failure path of the real job: a box the template's limits do not cover is refused at the CAD step."""
    inputs = {**au.default_inputs(), "n_doe": 8, "cells_per_axis": 16,
              "bounds": {**au.default_inputs()["bounds"], "base_length": [0.005, 2.0]}}
    run = au.run_pipeline(au.plate_pipeline(), inputs, out=str(tmp_path / "bad"), log=lambda _m: None)
    assert run.status == "failed"
    assert run.record("cad").status == "failed"
    assert "validity limits" in run.record("cad").reason
    assert run.record("mesh").status == "skipped"
    assert run.record("report").status == "skipped"
