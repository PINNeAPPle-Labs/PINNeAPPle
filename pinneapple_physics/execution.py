"""Stopping a long run on purpose: cancellation, a wall-clock budget, and a checkpoint that survives both.

A solver that cannot be stopped is a solver that owns the machine until it finishes or is killed, and a
solver that is killed leaves nothing behind. Both are avoidable, and neither needs threads or signals: a
numeric loop already passes through one place per iteration, so the honest design is **cooperative** — the
loop asks a :class:`Control` whether it should keep going, and the caller gets a status instead of an
exception from the operating system.

    >>> from pinneapple_physics.execution import run
    >>> def solve(control):
    ...     total = 0.0
    ...     for step in range(1000):
    ...         control.check()          # raises Cancelled or TimedOut, which run() turns into a status
    ...         total += step
    ...         if step % 100 == 0:
    ...             control.save({"step": step, "total": total})
    ...     return total
    >>> outcome = run(solve, timeout=5.0)
    >>> outcome.status
    'completed'

What :func:`run` gives back is an :class:`Outcome` — the value, the status (``completed``, ``cancelled``,
``timed_out`` or ``failed``), how long it took, and the checkpoints it collected. A cancelled or timed-out
run is **not** an error: it is a result with a status, and the checkpoints are what makes it resumable.
``control.resume`` hands the last checkpoint of a previous run back to the loop, so resuming is passing the
same callable and the previous outcome's checkpoints.

What this deliberately does not do: it does not interrupt a call that never returns. A solver that spends
ten minutes inside one linear solve cannot be stopped from here, and pretending otherwise — by running the
work in a thread and abandoning it — would leak a thread and a GPU allocation. The contract is that the
loop polls; a loop that does not poll is not cancellable and says so by timing out only between polls.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

#: The four ways a run can end.
STATUSES: tuple[str, ...] = ("completed", "cancelled", "timed_out", "failed")


class Cancelled(Exception):
    """The caller asked the run to stop."""


class TimedOut(Exception):
    """The run used its wall-clock budget."""


class Token:
    """A cancellation flag that can be set from anywhere — a signal handler, a request, another thread."""

    def __init__(self) -> None:
        self._cancelled = False
        self._reason = ""

    def cancel(self, reason: str = "") -> None:
        self._cancelled = True
        self._reason = reason

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> str:
        return self._reason


@dataclass
class Control:
    """What a run polls: whether to stop, how long it has left, and where to leave a checkpoint."""

    token: Token | None = None
    timeout: float | None = None
    resume: Any = None
    checkpoints: list[Any] = field(default_factory=list)
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self._started = self.clock()
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError(f"a timeout must be positive; got {self.timeout}")

    def check(self) -> None:
        """Raise if the run should stop. Call this once per iteration."""
        if self.token is not None and self.token.cancelled:
            raise Cancelled(self.token.reason or "cancelled by the caller")
        if self.timeout is not None and self.elapsed >= self.timeout:
            raise TimedOut(f"the run used its {self.timeout:g}s budget")

    def save(self, state: Any) -> None:
        """Leave a checkpoint. The last one is what a resumed run is handed."""
        self.checkpoints.append(state)

    @property
    def elapsed(self) -> float:
        return self.clock() - self._started

    @property
    def remaining(self) -> float | None:
        return None if self.timeout is None else max(0.0, self.timeout - self.elapsed)


@dataclass(frozen=True)
class Outcome:
    """How a run ended, and what it left behind."""

    status: str
    value: Any = None
    elapsed: float = 0.0
    checkpoints: tuple[Any, ...] = ()
    error: BaseException | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}; got {self.status!r}")

    @property
    def finished(self) -> bool:
        return self.status == "completed"

    @property
    def resumable(self) -> bool:
        """A run that stopped on purpose with a checkpoint can be continued; a failed one may not be."""
        return self.status in ("cancelled", "timed_out") and bool(self.checkpoints)

    def describe(self) -> str:
        detail = f" ({self.error})" if self.error is not None else ""
        return f"{self.status} after {self.elapsed:.3f}s, {len(self.checkpoints)} checkpoint(s){detail}"


def run(
    fn: Callable[[Control], Any],
    *,
    timeout: float | None = None,
    token: Token | None = None,
    resume: Any = None,
    clock: Callable[[], float] = time.monotonic,
) -> Outcome:
    """Run ``fn(control)`` under a budget, and report how it ended instead of raising.

    ``fn`` must call ``control.check()`` once per iteration; that is the whole contract, and it is the only
    one that works for numeric code without leaking a thread.
    """
    control = Control(token=token, timeout=timeout, resume=resume, clock=clock)
    started = clock()
    try:
        value = fn(control)
    except Cancelled as exc:
        return Outcome("cancelled", None, clock() - started, tuple(control.checkpoints), exc)
    except TimedOut as exc:
        return Outcome("timed_out", None, clock() - started, tuple(control.checkpoints), exc)
    except Exception as exc:  # noqa: BLE001 - a failed run is a status, not a crash the caller cannot read
        return Outcome("failed", None, clock() - started, tuple(control.checkpoints), exc)
    return Outcome("completed", value, clock() - started, tuple(control.checkpoints))
