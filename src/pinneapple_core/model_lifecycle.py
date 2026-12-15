"""Whether a model is still the right one, and whether a replacement has earned its place.

Two questions a model lifecycle has to answer with numbers rather than dates.

**Is it still right?** :func:`assess_drift` in :mod:`pinneapple_analysis.uncertainty.drift` answers whether a batch of
predictions has lost accuracy, calibration or domain coverage. What it cannot answer is what a model has *forgotten*:
a network fine-tuned on a new task can keep its score on the new one and quietly lose the old one, and an average
accuracy that never fell will not show it. :func:`continual` computes the three standard numbers from the evaluation
matrix ``R[i][j]`` — performance on task ``j`` after the model has been trained through task ``i`` — so the loss is
measured per task and against the best the model ever was on it.

**May it be replaced?** An approved model is an approval of a specific artifact against a specific evidence. Swapping
the artifact while the approval stays is how a model nobody evaluated ends up in service. :func:`replacement` lists
every reason a candidate may not take an approved model's place, and the first of them is that there is no evidence at
all.

    from pinneapple_core.model_lifecycle import continual, replacement

    continual(R)["forgetting"]        # what it lost on the tasks it is no longer trained on
    replacement(approved, candidate)  # [] -- or the reasons it may not
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: What :func:`continual` reports. ``accuracy`` is the usual average over the final row, ``forgetting`` is the mean
#: drop from each task's best-ever score to its final one, and ``backward_transfer`` is the signed mean change -- a
#: positive one means the later training helped the earlier tasks, which forgetting alone cannot show.
MEASURES: tuple[str, ...] = ("accuracy", "forgetting", "backward_transfer")


class LifecycleError(ValueError):
    """A lifecycle question asked of something that cannot answer it."""


class ReplacementRefused(RuntimeError):
    """A candidate tried to take an approved model's place without the evidence the policy asks for."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def _matrix(R: Any) -> np.ndarray:
    matrix = np.asarray(R, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise LifecycleError(f"the evaluation matrix must be (n_tasks_evaluated, n_tasks) with at least two of each; "
                             f"got {matrix.shape}")
    if matrix.shape[0] != matrix.shape[1]:
        # R[i][j] is "task j after training through task i": the diagonal is only meaningful on a square matrix, and
        # every one of the three measures reads it.
        raise LifecycleError(f"the matrix must be square -- R[i][j] is task j after training through task i, so the "
                             f"diagonal is what the model scored on a task when it had just learned it; got "
                             f"{matrix.shape}. Pad the rows you did not evaluate with nan.")
    return matrix


def continual(R: Any) -> dict[str, Any]:
    """Accuracy, forgetting and backward transfer from the evaluation matrix of a sequential fit.

    ``R[i][j]`` is the score on task ``j`` of the model after it finished training on task ``i``; ``nan`` marks a cell
    nobody evaluated, and every measure skips the cells it cannot use rather than treating them as zero -- a task that
    was never evaluated has not been forgotten and has not been retained either.
    """
    matrix = _matrix(R)
    n = matrix.shape[0]
    final = matrix[-1]
    accuracy = float(np.nanmean(final))

    forgotten: list[float] = []
    transfers: list[float] = []
    for task in range(n - 1):
        before = matrix[task:n - 1, task]                 # the task's score after each later fit, before the last one
        if not np.isfinite(before).any() or not np.isfinite(final[task]):
            continue
        forgotten.append(float(np.nanmax(before) - final[task]))
        transfers.append(float(final[task] - matrix[task, task]))
    return {"accuracy": accuracy,
            "forgetting": float(np.mean(forgotten)) if forgotten else 0.0,
            "backward_transfer": float(np.mean(transfers)) if transfers else 0.0,
            "n_tasks": int(n), "n_evaluated": int(np.isfinite(matrix).sum()),
            "per_task": [float(v) if np.isfinite(v) else None for v in final],
            "measures": list(MEASURES),
            "rule": "R[i][j] is the score on task j after training through task i; nan means not evaluated"}


def forgot(R: Any, *, tolerance: float = 0.0) -> list[int]:
    """The tasks whose final score is below their own best by more than ``tolerance``, worst first."""
    matrix = _matrix(R)
    losses = []
    for task in range(matrix.shape[1] - 1):
        column = matrix[task:-1, task]
        if not np.isfinite(column).any() or not np.isfinite(matrix[-1, task]):
            continue
        drop = float(np.nanmax(column) - matrix[-1, task])
        if drop > tolerance:
            losses.append((drop, task))
    return [task for _, task in sorted(losses, reverse=True)]


# ---------------------------------------------------------------------------------------------- the promotion policy
@dataclass
class Version:
    """One model version as the lifecycle sees it: its card, when it was made, and what it was measured at."""

    name: str
    card: Any = None
    created: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    #: Which way is better for each metric: ``"max"`` (an accuracy) or ``"min"`` (an error). It is declared and not
    #: inferred, because "0.08 is better than 0.10" is true for an RMSE and false for an R². A metric with no declared
    #: direction is refused rather than assumed to be higher-is-better, which would reject every improving error.
    senses: dict[str, str] = field(default_factory=dict)

    @property
    def approved(self) -> bool:
        """Whether its own evidence says it passed. Nothing else can make a version approved."""
        validation = dict(getattr(self.card, "validation", None) or {})
        return bool(validation.get("decision") == "APPROVED" or validation.get("approved") is True)

    @property
    def revalidated_at(self) -> str:
        """When the evidence behind this version was produced, empty when there is none."""
        validation = dict(getattr(self.card, "validation", None) or {})
        return str(validation.get("at") or validation.get("created_at") or validation.get("evaluated_at") or "")


def replacement(approved: Version, candidate: Version, *, tasks: tuple[str, ...] = (),
                allow_metric_regression: dict[str, float] | None = None) -> list[str]:
    """Every reason ``candidate`` may not take ``approved``'s place. Empty means it may.

    The policy is deliberately about **evidence** and not about timestamps or names: a candidate has to bring its own
    validation, that validation has to be newer than the version it replaces (or it is the same approval being reused
    for a different artifact, which is the failure this exists to stop), and it has to have been measured on every
    task the approved model is trusted for. A metric that got worse is allowed only where the caller says by how much.
    """
    reasons: list[str] = []
    if not approved.approved:
        reasons.append(f"{approved.name} is not an approved model, so there is no approval to replace")

    card = getattr(candidate, "card", None)
    validation = dict(getattr(card, "validation", None) or {}) if card is not None else {}
    if not validation:
        reasons.append(f"{candidate.name} carries no validation evidence: an approval cannot be inherited by a "
                       "different artifact")
    else:
        decision = validation.get("decision") or ("APPROVED" if validation.get("approved") is True else "")
        if decision != "APPROVED":
            reasons.append(f"{candidate.name} was evaluated and did not pass (decision={decision or 'none'})")
        if not candidate.revalidated_at:
            reasons.append(f"{candidate.name}'s evidence has no date, so it cannot be newer than the approval it "
                           "would replace")
        elif approved.revalidated_at and candidate.revalidated_at <= approved.revalidated_at:
            reasons.append(f"{candidate.name}'s evidence ({candidate.revalidated_at}) is not newer than "
                           f"{approved.name}'s ({approved.revalidated_at}): the same approval cannot be moved to a "
                           "different artifact")

    covered = set(validation.get("tasks") or validation.get("outputs") or ())
    lacking = [task for task in tasks if task not in covered]
    if tasks and lacking:
        reasons.append(f"{candidate.name} was not measured on {', '.join(lacking)}: it cannot replace a model that is "
                       "trusted for them")

    allowed = dict(allow_metric_regression or {})
    for metric, was in approved.metrics.items():
        now = candidate.metrics.get(metric)
        if now is None:
            reasons.append(f"{candidate.name} reports no {metric}, and {approved.name} is trusted at {was:g}")
            continue
        sense = candidate.senses.get(metric) or approved.senses.get(metric)
        if sense not in ("max", "min"):
            reasons.append(f"{metric} has no declared direction, and whether {now:g} is better or worse than {was:g} "
                           "depends on it: say so with Version(senses={'" + metric + "': 'min'})")
            continue
        slack = abs(float(allowed.get(metric, 0.0)))
        worse = (was - now) if sense == "max" else (now - was)
        if worse > slack:
            reasons.append(f"{metric} {'fell' if sense == 'max' else 'rose'} from {was:g} to {now:g}, more than the "
                           f"{slack:g} the caller allowed")
    return reasons


def require_replacement(approved: Version, candidate: Version, **kwargs: Any) -> Version:
    """The candidate, or a refusal listing every reason it may not replace the approved model."""
    reasons = replacement(approved, candidate, **kwargs)
    if reasons:
        raise ReplacementRefused(reasons)
    return candidate
