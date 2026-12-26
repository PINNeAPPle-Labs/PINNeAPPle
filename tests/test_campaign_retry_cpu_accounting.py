"""CPU-hour accounting includes every completed attempt in a campaign invocation."""

import pytest

from pinneapple_orchestration.campaign import Campaign, Case, Outcome


class SyntheticBackend:
    """Yield deterministic local fixtures without executing any solver."""

    name = "synthetic"

    def __init__(self, *, fail_until=1):
        self.fail_until = fail_until
        self.calls = []

    def run(self, jobs, solver=None, on_outcome=None):
        for job in jobs:
            self.calls.append((job.key, job.attempt))
            ok = job.attempt > self.fail_until
            outcome = Outcome(
                case_id=job.case.id,
                key=job.key,
                attempt=job.attempt,
                ok=ok,
                outputs={"f": 1.0} if ok else {},
                failure="" if ok else "timeout",
                wall_s=60.0 if job.attempt == 1 else 30.0,
                cores=job.cores,
            )
            if on_outcome is not None:
                on_outcome(outcome)
            yield outcome


def campaign(tmp_path, backend, cases=None, **kwargs):
    return Campaign(
        [Case(id="case0", params={"x": 1.0})] if cases is None else cases,
        None,
        backend=backend,
        workroot=tmp_path / "work",
        cores_per_run=2,
        max_attempts=2,
        **kwargs,
    )


@pytest.mark.parametrize("fail_until, final_ok", [(1, True), (2, False)])
def test_retry_cpu_hours_include_failed_attempts(tmp_path, fail_until, final_ok):
    backend = SyntheticBackend(fail_until=fail_until)
    run = campaign(tmp_path, backend)
    result = run.run()

    assert len(backend.calls) == 2
    assert [out.wall_s for out in run.outcomes] == [60.0, 30.0]
    assert result.report.cpu_hours == pytest.approx(0.05)
    assert result.report.n_executed == 1 and result.report.n_retried == 1
    assert result.report.n_failed == (0 if final_ok else 1)
    assert result.rows[0]["ok"] is final_ok
    assert result.rows[0]["wall_s"] == 30.0 and result.rows[0]["attempt"] == 2


def test_shared_and_cached_rows_do_not_add_attempt_cpu_hours(tmp_path):
    backend = SyntheticBackend()
    same = [Case(id="case0", params={"x": 1.0}), Case(id="case1", params={"x": 1.0})]
    run = campaign(tmp_path, backend, same, cache_dir=tmp_path / "cache")
    first = run.run()

    assert len(backend.calls) == 2
    assert first.report.cpu_hours == pytest.approx(0.05)
    assert first.report.n_executed == 1 and first.report.n_shared == 1
    assert first.report.n_cached == 1
    assert [row["source"] for row in first.rows] == ["executed", "shared"]

    second = run.run()
    assert len(backend.calls) == 2 and len(run.outcomes) == 2
    assert second.report.cpu_hours == 0.0
    assert second.report.n_executed == 0 and second.report.n_retried == 0
    assert second.report.n_cached == 2 and second.report.n_shared == 0


def test_cpu_hours_are_scoped_to_this_invocation(tmp_path):
    backend = SyntheticBackend()
    run = campaign(tmp_path, backend)

    first = run.run()
    second = run.run()

    assert len(backend.calls) == 4 and len(run.outcomes) == 4
    assert first.report.cpu_hours == pytest.approx(0.05)
    assert second.report.cpu_hours == pytest.approx(0.05)
    assert first.report.n_retried == second.report.n_retried == 1


def test_single_attempt_and_empty_campaign_cpu_hours(tmp_path):
    backend = SyntheticBackend(fail_until=0)
    result = campaign(tmp_path, backend).run()
    assert result.report.cpu_hours == pytest.approx(0.033333)
    assert result.report.n_executed == 1 and result.report.n_retried == 0

    empty = campaign(tmp_path, backend, []).run()
    assert empty.report.cpu_hours == 0.0
    assert empty.report.n_executed == 0 and empty.report.n_retried == 0
