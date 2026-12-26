"""Inert scheduler status and retry regressions (no submission or solver execution)."""

import subprocess
from pathlib import Path

import pytest

from pinneapple_orchestration.campaign import (
    Campaign,
    Case,
    CloudBatchBackend,
    CommandResult,
    SlurmBackend,
)


@pytest.fixture(autouse=True)
def _no_subprocess(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("scheduler fixture must not execute any subprocess")

    monkeypatch.setattr(subprocess, "run", unexpected)


def _backend(kind, state, log):
    submitted = []

    def submit(jobdir, filename):
        submitted.append(Path(jobdir))
        if log:
            (Path(jobdir) / filename).write_text(log)
        return str(len(submitted))

    if kind == "slurm":

        def runner(argv, *, cwd=None, timeout=None):
            if argv[0] == "sbatch":
                return CommandResult(list(argv), 0, stdout=submit(cwd, "log.slurm"))
            assert argv[0] == "squeue", argv
            assert argv[3] == str(len(submitted))
            return CommandResult(list(argv), 0, stdout=f"{len(submitted)}|{state}")

        backend = SlurmBackend(runner=runner, poll_s=0)
    else:

        def poll(ids):
            assert ids == [str(len(submitted))]
            return {ids[0]: state}

        backend = CloudBatchBackend(lambda job: submit(job.workdir, "job.log"), poll, poll_s=0)
    return backend, submitted


@pytest.mark.parametrize("kind", ["slurm", "cloud"])
@pytest.mark.parametrize("log", ["", "scheduler diagnostic"])
@pytest.mark.parametrize(
    ("state", "failure", "attempts"),
    [
        ("CANCELLED", "cancelled", 1),
        ("FAILED", "crashed", 2),
        ("TIMEOUT", "timeout", 2),
        ("NODE_FAIL", "crashed", 2),
        ("OUT_OF_MEMORY", "crashed", 2),
    ],
)
def test_terminal_status_and_default_retry(tmp_path, kind, log, state, failure, attempts):
    backend, submitted = _backend(kind, state, log)
    campaign = Campaign(
        [Case("opaque", command=["never-executed"])],
        solver=None,
        backend=backend,
        workroot=tmp_path,
        max_attempts=2,
    )
    result = campaign.run()
    assert len(submitted) == attempts
    assert len(campaign.outcomes) == attempts
    assert result.report.n_retried == attempts - 1
    assert result.report.failures == {failure: 1}
    for outcome in campaign.outcomes:
        assert not outcome.ok
        assert outcome.error == state
        assert outcome.failure == failure
        assert outcome.log_excerpt == log
    assert result.rows[0]["status"] == failure
    assert result.rows[0]["failure"] == failure
    assert result.rows[0]["error"] == state
    assert result.rows[0]["log_excerpt"] == log
    assert result.rows[0]["attempt"] == attempts


@pytest.mark.parametrize("kind", ["slurm", "cloud"])
@pytest.mark.parametrize("log", ["", "scheduler diagnostic"])
def test_explicit_cancellation_retry_opt_in(tmp_path, kind, log):
    backend, submitted = _backend(kind, "CANCELLED", log)
    campaign = Campaign(
        [Case("opaque", command=["never-executed"])],
        solver=None,
        backend=backend,
        workroot=tmp_path,
        retry_on=("cancelled",),
        max_attempts=2,
    )
    result = campaign.run()
    assert len(submitted) == 2
    assert [outcome.attempt for outcome in campaign.outcomes] == [1, 2]
    assert all(outcome.failure == "cancelled" for outcome in campaign.outcomes)
    assert all(outcome.error == "CANCELLED" for outcome in campaign.outcomes)
    assert all(outcome.log_excerpt == log for outcome in campaign.outcomes)
    assert result.report.n_retried == 1
    assert result.rows[0]["status"] == "cancelled"
    assert result.rows[0]["attempt"] == 2
