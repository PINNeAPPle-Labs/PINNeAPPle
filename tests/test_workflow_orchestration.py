"""Workflow orchestration: typed ports, cache, checkpoint, retry, cancellation, reproduction."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from pinneapple_core.workflows import Workflow, WorkflowRunner, check_outputs
from pinneapple_core.workflows.dag import TYPES, Step, WorkflowError
from pinneapple_core.workflows.events import dag_hash


def _sh(script: Path) -> list[str]:
    return ["sh", str(script)]


def _step(tmp_path: Path, name: str, body: str, **kw) -> Step:
    script = tmp_path / f"{name}.sh"
    script.write_text("#!/bin/sh\nset -e\n" + body + "\n")
    return Step(name, "command", {"argv": _sh(script)}, **kw)


def _statuses(runner: WorkflowRunner, run_id: str) -> dict[str, str]:
    return {s["step_id"]: s["status"] for s in runner.steps(run_id)}


def _events(runner: WorkflowRunner, run_id: str) -> list[dict]:
    return runner.events_of(run_id)


# ---------------------------------------------------------------------------
# typed IO
# ---------------------------------------------------------------------------

def test_a_declared_output_is_a_contract_and_a_missing_port_fails_the_step():
    step = Step("solve", "command", produces={"energy": "number"})
    assert check_outputs(step, {"energy": 1.5}) == {"energy": 1.5}
    with pytest.raises(WorkflowError, match="'energy' is missing"):
        check_outputs(step, {})
    with pytest.raises(WorkflowError, match="declared 'number'"):
        check_outputs(step, {"energy": "1.5"})
    with pytest.raises(WorkflowError, match="not a mapping"):
        check_outputs(step, [1.5])


def test_a_boolean_is_not_a_number():
    step = Step("solve", "command", produces={"energy": "number"})
    with pytest.raises(WorkflowError, match="is bool, declared 'number'"):
        check_outputs(step, {"energy": True})
    ok = Step("flag", "command", produces={"converged": "bool"})
    assert check_outputs(ok, {"converged": True}) == {"converged": True}


def test_a_step_that_declares_nothing_is_not_checked():
    assert check_outputs(Step("free", "command"), {"anything": object()}) is not None


def test_an_undeclared_type_is_refused_when_the_workflow_is_validated():
    with pytest.raises(WorkflowError, match="known types are"):
        Workflow("w", [Step("a", "command", produces={"x": "blob"})])
    assert set(TYPES) >= {"string", "number", "bool", "list", "dict", "file"}


def test_declared_ports_survive_the_json_round_trip():
    wf = Workflow("w", [Step("a", "command", produces={"energy": "number", "path": "file"})])
    again = Workflow.from_dict(json.loads(json.dumps(wf.to_dict())))
    assert again.step("a").produces == {"energy": "number", "path": "file"}


def test_a_step_whose_output_breaks_its_declaration_is_recorded_as_failed(tmp_path):
    runner = WorkflowRunner(tmp_path / "runs", cache=False, events=False)
    wf = Workflow("typed", [Step("a", "command", {"argv": ["sh", "-c", "echo '{\"n\": \"not a number\"}' "
                                                                  "> outputs.json"]},
                                produces={"n": "number"})])
    run = runner.run(wf)
    assert run["status"] == "failed"
    assert _statuses(runner, run["id"]) == {"a": "failed"}
    assert "declared 'number'" in runner.steps(run["id"])[0]["error"]


# ---------------------------------------------------------------------------
# caching: a step with the same content is not run twice
# ---------------------------------------------------------------------------

def test_the_same_content_skips_instead_of_running_again(tmp_path):
    marker = tmp_path / "ran.txt"
    runner = WorkflowRunner(tmp_path / "runs")
    wf = Workflow("cached", [_step(tmp_path, "mesh", f'echo run >> {marker}')])

    first = runner.run(wf)
    second = runner.run(wf)

    assert _statuses(runner, first["id"]) == {"mesh": "done"}
    assert _statuses(runner, second["id"]) == {"mesh": "skipped"}
    assert marker.read_text().count("run") == 1  # executed once, reused the second time
    skipped = runner.steps(second["id"])[0]
    assert skipped["reused_from"].endswith("/mesh")
    assert any(e["event"] == "step.finished" and e.get("reused_from") for e in _events(runner, second["id"]))


def test_changing_an_input_file_changes_the_hash_and_runs_the_step_again(tmp_path):
    marker = tmp_path / "ran.txt"
    deck = tmp_path / "deck.inp"
    deck.write_text("first\n")
    runner = WorkflowRunner(tmp_path / "runs", events=False, input_root=tmp_path)
    wf = Workflow("inputs", [_step(tmp_path, "solve", f'echo run >> {marker}', inputs=["deck.inp"])])

    a = runner.run(wf)
    b = runner.run(wf)
    deck.write_text("second\n")
    c = runner.run(wf)

    assert _statuses(runner, a["id"]) == {"solve": "done"}
    assert _statuses(runner, b["id"]) == {"solve": "skipped"}
    assert _statuses(runner, c["id"]) == {"solve": "done"}
    assert marker.read_text().count("run") == 2
    hashes = [runner.steps(r["id"])[0]["hash"] for r in (a, b, c)]
    assert hashes[0] == hashes[1] != hashes[2]


# ---------------------------------------------------------------------------
# checkpoint and resume
# ---------------------------------------------------------------------------

def test_a_failed_run_resumes_where_it_stopped(tmp_path):
    marker = tmp_path / "ran.txt"
    gate = tmp_path / "gate"

    def build() -> Workflow:
        return Workflow("resume", [
            _step(tmp_path, "mesh", f'echo mesh >> {marker}'),
            _step(tmp_path, "solve", f'echo solve >> {marker}\ntest -f {gate}'),
            _step(tmp_path, "post", f'echo post >> {marker}', needs=["solve"]),
        ])

    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    failed = runner.run(build())
    assert failed["status"] == "failed"
    assert _statuses(runner, failed["id"]) == {"mesh": "done", "solve": "failed", "post": "cancelled"}
    assert marker.read_text().split() == ["mesh", "solve"]  # solve ran and failed; post never started

    gate.write_text("open\n")  # the reason the step failed is gone; the work before it is not redone
    resumed = runner.run(run_id=failed["id"])

    assert resumed["status"] == "done"
    assert _statuses(runner, failed["id"]) == {"mesh": "done", "solve": "done", "post": "done"}
    assert marker.read_text().split() == ["mesh", "solve", "solve", "post"]  # mesh was not redone
    assert any(e["event"] == "run.started" and e.get("resumed") for e in _events(runner, failed["id"]))


def test_a_failed_step_blocks_what_needs_it_instead_of_running_it(tmp_path):
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("dependent", [
        Step("a", "command", {"argv": ["sh", "-c", "exit 3"]}),
        Step("b", "command", {"argv": ["sh", "-c", "true"]}, needs=["a"]),
    ])
    run = runner.run(wf)
    assert _statuses(runner, run["id"]) == {"a": "failed", "b": "cancelled"}
    cancelled = [e for e in _events(runner, run["id"]) if e["event"] == "step.cancelled"]
    assert cancelled and cancelled[0]["step_id"] == "b"
    assert "did not finish" in cancelled[0]["why"]


# ---------------------------------------------------------------------------
# retry
# ---------------------------------------------------------------------------

def test_a_step_is_retried_and_the_retries_are_in_the_record(tmp_path):
    counter = tmp_path / "attempts"
    script = tmp_path / "flaky.sh"
    script.write_text(
        "#!/bin/sh\n"
        f'n=$(cat {counter} 2>/dev/null || echo 0)\n'
        "n=$((n+1))\n"
        f'echo $n > {counter}\n'
        'test "$n" -ge 3\n'
    )
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("flaky", [Step("solve", "command", {"argv": _sh(script)}, retries=2)])

    run = runner.run(wf)

    assert run["status"] == "done"
    assert counter.read_text().strip() == "3"          # failed twice, succeeded on the third attempt
    step = runner.steps(run["id"])[0]
    assert step["status"] == "done" and step["attempts"] == 3
    retries = [e for e in _events(runner, run["id"]) if e["event"] == "step.retry"]
    assert [e["next_attempt"] for e in retries] == [2, 3]
    assert "exited with code 1" in retries[0]["why"]


def test_a_step_that_never_succeeds_is_failed_with_the_error_and_the_log(tmp_path):
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("doomed", [Step("solve", "command", {"argv": ["sh", "-c", "echo boom >&2; exit 7"]},
                                  retries=1)])
    run = runner.run(wf)
    assert run["status"] == "failed"
    step = runner.steps(run["id"])[0]
    assert step["attempts"] == 2
    assert "exited with code 7" in step["error"]
    assert "boom" in runner.log(run["id"], "solve")
    finished = [e for e in _events(runner, run["id"]) if e["event"] == "step.finished"]
    assert "after 2 attempt(s)" in finished[-1]["error"]  # the count a reader needs at 03:00


# ---------------------------------------------------------------------------
# cancellation
# ---------------------------------------------------------------------------

def test_cancellation_stops_starting_work_and_lets_the_running_step_finish(tmp_path):
    first_done = tmp_path / "first_done"
    ran = tmp_path / "ran.txt"
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("cancel", [
        _step(tmp_path, "a", f'echo a >> {ran}\ntouch {first_done}'),
        _step(tmp_path, "b", f'echo b >> {ran}'),
        _step(tmp_path, "c", f'echo c >> {ran}'),
    ], max_parallel=1)

    run = runner.run(wf, should_stop=first_done.exists)

    assert _statuses(runner, run["id"]) == {"a": "done", "b": "cancelled", "c": "cancelled"}
    assert ran.read_text().split() == ["a"]            # the step already running completed, the rest never ran
    assert run["status"] == "cancelled"
    cancelled = [e for e in _events(runner, run["id"]) if e["event"] == "step.cancelled"]
    assert {e["step_id"] for e in cancelled} == {"b", "c"}
    assert {e["why"] for e in cancelled} == {"cancelled"}


# ---------------------------------------------------------------------------
# versioning and reproduction
# ---------------------------------------------------------------------------

def test_a_run_carries_its_workflow_and_replays_from_the_record(tmp_path):
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("versioned", [
        _step(tmp_path, "mesh", "true"),
        _step(tmp_path, "solve", "true", needs=["mesh"]),
    ], metadata={"case": "beam"})

    run = runner.run(wf, metadata={"case": "beam"})
    recorded = runner.workflow(run["id"])

    assert recorded.to_dict() == wf.to_dict()
    assert run["workflow"]["steps"][1]["needs"] == ["mesh"]
    assert run["metadata"] == {"case": "beam"}
    assert dag_hash(runner.get_run(run["id"])["workflow"]) == dag_hash(wf.to_dict())


def test_the_same_workflow_hashes_the_same_way_across_runs_and_a_different_one_does_not(tmp_path):
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("stable", [_step(tmp_path, "solve", "true")])
    other = Workflow("stable", [_step(tmp_path, "solve", "true"),
                                Step("noop", "command", {"argv": ["sh", "-c", "true"]}, needs=["solve"])])

    first = runner.run(wf)
    second = runner.run(wf)
    third = runner.run(other)

    hashes = [[s["hash"] for s in runner.steps(r["id"])] for r in (first, second, third)]
    assert hashes[0] == hashes[1]           # same content, same hash
    assert hashes[0] != hashes[2]           # an extra dependent step is a different graph

    starts = [e for e in _events(runner, first["id"]) if e["event"] == "run.started"]
    assert starts[0]["dag"] == dag_hash(wf.to_dict())
    assert starts[0]["dag"] == dag_hash(Workflow.from_dict(json.loads(json.dumps(wf.to_dict()))).to_dict())


def test_the_run_record_is_enough_to_rebuild_the_workflow_on_a_clean_root(tmp_path):
    """Reproduction: the definition travels with the run, not with the process that started it."""
    root = tmp_path / "runs"
    wf = Workflow("portable", [_step(tmp_path, "mesh", "true"), _step(tmp_path, "solve", "true", needs=["mesh"])])
    run_id = WorkflowRunner(root, cache=False, events=False).run(wf)["id"]

    other = WorkflowRunner(root, cache=False, events=False)
    rebuilt = other.workflow(run_id)
    assert [s.id for s in rebuilt.steps] == ["mesh", "solve"]
    assert rebuilt.order() == ["mesh", "solve"]
    assert [s.params for s in rebuilt.steps] == [s.params for s in wf.steps]


def test_a_run_takes_measurements_of_itself(tmp_path):
    runner = WorkflowRunner(tmp_path / "runs", cache=False)
    wf = Workflow("measured", [_step(tmp_path, "solve", "true")])
    run = runner.run(wf)
    assert run["started"] and run["finished"]
    assert run["finished"] >= run["started"]
    assert runner.compute_seconds(run["id"]) >= 0.0
    assert runner.storage_bytes(run["id"]) >= 0
    assert runner.runs() and runner.runs()[0]["id"] == run["id"]
    assert time.time() - run["finished"] < 60
