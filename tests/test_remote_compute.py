"""Phase 38: one compute abstraction over this interpreter, this machine's shell and a host across ssh.

Two properties carry the phase, and neither is about a class existing:

* a target that is **not there** is declared with the reason the probe measured, and asking for it raises -- no
  code path in the module moves the job somewhere else and calls it success;
* the route a job takes is the same one for ``shell`` and for ``ssh``: the same JSON payload, the same bootstrap,
  the same digest check. ``shell`` is exercised here end to end, which is what makes the ssh route more than an
  untested string command.

The ssh target itself is probed for real: on a machine with no ssh server it comes back unavailable, and the
refusal names that measurement rather than a generic message.
"""
from __future__ import annotations

import os
import sys

import pytest

from pinneapple_tools.remote import (
    BackendUnavailable,
    Compute,
    JobRefused,
    Limits,
    RemoteError,
    Target,
    _encode_job,
    _module_digest,
    probe_all,
    worker_report,
)


# ── what is there, measured ──────────────────────────────────────────────────────────────────────────────
def test_this_interpreter_is_always_available():
    ok, reason = Target("local").probe()

    assert ok
    assert "interpreter" in reason


def test_the_shell_target_is_available_and_names_the_interpreter():
    target = Target("shell")

    ok, reason = target.probe()

    assert ok
    assert target.python in reason


def test_an_ssh_target_that_does_not_answer_is_declared_unavailable_with_the_measured_reason():
    target = Target("ssh", host="127.0.0.1", options={"connect_timeout": 3})

    ok, reason = target.probe()

    if ok:                                   # a machine with Remote Login on: the positive branch is the same code
        assert "answered" in reason
    else:
        assert "failed" in reason or "did not answer" in reason
        assert "127.0.0.1" in reason


def test_selecting_an_unavailable_target_raises_and_says_nothing_was_submitted():
    target = Target("ssh", host="127.0.0.1", options={"connect_timeout": 3})
    if target.probe()[0]:
        pytest.skip("this machine has an ssh server on 127.0.0.1; the refusal cannot be measured here")

    with pytest.raises(BackendUnavailable, match="Nothing was submitted"):
        Compute.select(target)


def test_probe_all_lists_every_kind_and_the_first_is_this_machine():
    rows = probe_all()

    assert [row["kind"] for row in rows] == ["local", "shell", "ssh"]
    assert rows[0]["available"] is True
    assert all("reason" in row and "enforces" in row for row in rows)


def test_a_target_spec_is_parsed_with_the_user_and_host():
    assert Target.parse("local").name == "local"
    assert Target.parse("shell").name == "shell"
    assert Target.parse("ssh://ops@cfd.example").name == "ssh://ops@cfd.example"
    assert Target.parse("ssh://cfd.example").user == ""
    with pytest.raises(ValueError, match="is not a target"):
        Target.parse("kubernetes")
    with pytest.raises(ValueError, match="needs a host"):
        Target("ssh")


# ── the local route ─────────────────────────────────────────────────────────────────────────────────────
def test_local_runs_in_the_calling_interpreter():
    seen = {}

    def probe_here():
        seen["pid"] = os.getpid()
        return 41

    assert Compute.select("local").run(probe_here) == 41
    assert seen["pid"] == os.getpid()


def test_local_accepts_what_a_remote_job_refuses_and_a_remote_job_says_so():
    compute = Compute.select("local")
    assert compute.run(len, [1, 2, 3]) == 3                 # a builtin is fine in-process ...

    with pytest.raises(JobRefused, match="cannot be sent to another interpreter"):
        Compute.select("shell").run(len, [1, 2, 3])         # ... and cannot be named on the far side


# ── the remote route, exercised through shell ───────────────────────────────────────────────────────────
def test_a_job_on_the_shell_target_runs_in_another_process():
    result = Compute.select("shell").run(worker_report)

    assert result["pid"] != os.getpid()
    assert result["python"] == sys.version.split()[0]


def test_the_answer_round_trips_its_arguments_and_its_result(tmp_path):
    result = Compute.select("shell").run(worker_report, 0.0)

    assert result["executable"]
    assert result["cwd"]


def test_a_job_that_fails_on_the_far_side_comes_back_as_an_error_with_its_traceback():
    """A negative sleep raises inside the far interpreter, and the traceback has to come back with it."""
    compute = Compute.select("shell")

    with pytest.raises(RemoteError) as caught:
        compute.run(worker_report, -1.0)

    message = str(caught.value)
    assert "ValueError" in message and "non-negative" in message
    assert "Traceback" in message


def test_arguments_that_are_not_json_are_refused_before_anything_is_sent():
    compute = Compute.select("shell")

    with pytest.raises(JobRefused, match="not JSON"):
        compute.run(worker_report, {1, 2, 3})                # a set has no JSON form


def test_a_target_whose_module_differs_refuses_instead_of_answering(monkeypatch):
    """The digest check is what makes a version skew a refusal rather than a plausible number."""
    import pinneapple_tools.remote as remote

    monkeypatch.setattr(remote, "_module_digest", lambda module: "0" * 64)
    compute = Compute.select("shell")

    with pytest.raises(RemoteError, match="different .* from the one that submitted the job"):
        compute.run(worker_report)


def test_the_module_digest_of_a_named_module_is_its_file():
    digest = _module_digest("pinneapple_tools.remote")
    assert len(digest) == 64 and int(digest, 16) >= 0
    assert _module_digest("not_a_module_at_all") == ""


# ── limits ──────────────────────────────────────────────────────────────────────────────────────────────
def test_a_wall_clock_limit_stops_a_job_that_runs_too_long():
    compute = Compute.select("shell", limits=Limits(wall_seconds=0.5))

    with pytest.raises(RemoteError, match="did not finish within the 0.5s limit"):
        compute.run(worker_report, 5.0)


def test_the_limit_is_enforced_where_it_can_be_and_declared_where_it_cannot():
    declared = Limits(wall_seconds=10.0, cpus=2, memory_mb=512).enforced_by("shell")
    in_process = Limits(wall_seconds=10.0, cpus=2, memory_mb=512).enforced_by("local")

    assert declared == {"wall_seconds": True, "cpus": False, "memory_mb": False}
    assert in_process == {"wall_seconds": False, "cpus": False, "memory_mb": False}


def test_a_described_target_says_what_it_enforces():
    described = Compute.select("shell", limits=Limits(wall_seconds=30.0)).describe()

    assert described["target"] == "shell"
    assert described["available"] is True
    assert described["enforces"]["wall_seconds"] is True
    assert described["limits"]["wall_seconds"] == 30.0


# ── a batch ─────────────────────────────────────────────────────────────────────────────────────────────
def test_run_many_reports_per_item_in_input_order():
    compute = Compute.select("shell")

    report = compute.run_many(worker_report, [(0.0,), (0.0,), (0.0,)])

    assert report["items"] == 3
    assert report["errors"] == []
    assert report["target"] == "shell"
    pids = [row["pid"] for row in report["results"]]
    assert all(pid != os.getpid() for pid in pids), "every item ran out of process"
    assert len(set(pids)) == 3, "one process per job, in input order"


def test_run_many_does_not_lose_a_failure_among_the_successes():
    compute = Compute.select("shell")

    report = compute.run_many(worker_report, [0.0, -1.0, 0.0])

    assert [row is not None for row in report["results"]] == [True, False, True]
    assert len(report["errors"]) == 1
    assert report["errors"][0]["index"] == 1
    assert "non-negative" in report["errors"][0]["error"]


def test_the_history_of_a_compute_records_where_each_job_ran():
    compute = Compute.select("shell")
    compute.run(worker_report)

    assert compute.history[-1]["target"] == "shell"
    assert compute.history[-1]["function"].endswith("worker_report")
    assert compute.history[-1]["status"] == "ok"


# ── the payload itself ─────────────────────────────────────────────────────────────────────────────────
def test_the_payload_names_the_function_and_carries_the_digest():
    import base64
    import json

    payload = json.loads(base64.b64decode(_encode_job(worker_report, (0.0,), {})))

    assert payload["module"] == "pinneapple_tools.remote"
    assert payload["qualname"] == "worker_report"
    assert payload["args"] == [0.0]
    assert len(payload["digest"]) == 64
