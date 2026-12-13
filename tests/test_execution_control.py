"""Stopping a long run on purpose: cancellation, a wall-clock budget, and a checkpoint that survives both."""
from __future__ import annotations

import pytest

from pinneapple_physics.execution import (
    STATUSES,
    Cancelled,
    Control,
    Outcome,
    TimedOut,
    Token,
    run,
)


class Clock:
    """A monotonic clock the test drives, so a timeout is a fact and not a sleep."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def _loop(control, steps=10, save_every=3):
    total = 0.0
    for step in range(steps):
        control.check()
        total += step
        if step % save_every == 0:
            control.save({"step": step, "total": total})
    return total


# -- the happy path ----------------------------------------------------------
def test_a_run_that_is_not_stopped_completes_and_returns_its_value():
    outcome = run(_loop)
    assert outcome.status == "completed"
    assert outcome.finished is True
    assert outcome.value == sum(range(10))
    assert outcome.error is None


def test_the_checkpoints_are_collected_in_the_order_they_were_left():
    outcome = run(_loop)
    assert [c["step"] for c in outcome.checkpoints] == [0, 3, 6, 9]


def test_an_outcome_describes_itself():
    assert run(_loop).describe().startswith("completed after ")
    assert "4 checkpoint(s)" in run(_loop).describe()


# -- cancellation ------------------------------------------------------------
def test_a_token_cancelled_before_the_run_stops_it_at_the_first_poll():
    token = Token()
    token.cancel("the user closed the tab")
    outcome = run(_loop, token=token)
    assert outcome.status == "cancelled"
    assert outcome.value is None
    assert "the user closed the tab" in str(outcome.error)


def test_a_token_cancelled_during_the_run_keeps_the_checkpoints_it_had():
    token = Token()

    def loop(control):
        for step in range(10):
            control.check()
            control.save({"step": step})
            if step == 4:
                token.cancel()
        return "never"

    outcome = run(loop, token=token)
    assert outcome.status == "cancelled"
    assert [c["step"] for c in outcome.checkpoints] == [0, 1, 2, 3, 4]
    assert outcome.resumable is True


def test_a_token_that_was_never_cancelled_reports_itself_as_such():
    token = Token()
    assert token.cancelled is False
    assert token.reason == ""


# -- the budget --------------------------------------------------------------
def test_a_run_that_uses_its_budget_is_timed_out_not_failed():
    clock = Clock(step=0.5)
    outcome = run(_loop, timeout=2.0, clock=clock)
    assert outcome.status == "timed_out"
    assert "2s budget" in str(outcome.error)
    assert outcome.value is None


def test_a_budget_that_is_not_positive_is_refused():
    with pytest.raises(ValueError, match="must be positive"):
        run(_loop, timeout=0.0)


def test_the_remaining_budget_counts_down():
    clock = Clock(step=0.5)
    control = Control(timeout=2.0, clock=clock)
    first = control.remaining
    control.check()
    assert control.remaining < first


def test_a_loop_that_never_polls_is_not_interrupted_and_that_is_the_contract():
    # cooperative cancellation cannot stop a call that never returns; pretending otherwise would leak a
    # thread and a GPU allocation. This test states the limit rather than hiding it.
    clock = Clock(step=1.0)
    outcome = run(lambda control: "finished anyway", timeout=0.5, clock=clock)
    assert outcome.status == "completed"
    assert outcome.value == "finished anyway"


# -- failure -----------------------------------------------------------------
def test_an_exception_inside_the_run_is_a_status_not_a_crash():
    def explode(control):
        control.save({"step": 0})
        raise RuntimeError("the matrix was singular")

    outcome = run(explode)
    assert outcome.status == "failed"
    assert isinstance(outcome.error, RuntimeError)
    assert "singular" in str(outcome.error)
    assert outcome.checkpoints == ({"step": 0},)
    assert outcome.resumable is False, "a failed run is not resumable without knowing why it failed"


def test_every_status_the_module_reports_is_one_it_documents():
    assert set(STATUSES) == {"completed", "cancelled", "timed_out", "failed"}


def test_an_outcome_with_an_unknown_status_is_refused():
    with pytest.raises(ValueError, match="status must be one of"):
        Outcome("probably_fine")


# -- resuming ----------------------------------------------------------------
def test_a_resumed_run_is_handed_the_last_checkpoint_of_the_previous_one():
    token = Token()

    def first(control):
        for step in range(10):
            control.check()
            control.save({"step": step})
            if step == 2:
                token.cancel()
        return "never"

    stopped = run(first, token=token)
    assert stopped.status == "cancelled"

    seen = {}

    def second(control):
        seen["resume"] = control.resume
        return "done"

    resumed = run(second, resume=stopped.checkpoints[-1])
    assert resumed.status == "completed"
    assert seen["resume"] == {"step": 2}


def test_a_completed_run_is_not_resumable_because_there_is_nothing_to_continue():
    assert run(_loop).resumable is False


def test_a_cancelled_run_without_a_checkpoint_is_not_resumable():
    token = Token()
    token.cancel()
    assert run(_loop, token=token).resumable is False


# -- the namespace -----------------------------------------------------------
def test_the_solve_namespace_reaches_the_execution_contract():
    import pinneapple as pp

    assert pp.solvers.run is run
    assert pp.solvers.Cancelled is Cancelled
    assert pp.solvers.TimedOut is TimedOut
    outcome = pp.solvers.run(_loop, timeout=30.0)
    assert outcome.status == "completed"
