"""Automatic domain expansion: what to run next, and the rule that stops the domain growing without evidence.

A validated domain goes stale the moment a query leaves it. The useful answer at that moment is not "rejected" but
*this path, at this distance from the evidence, is what you would have to check next* -- and then, after the check
ran, a domain that grew **because a comparison was made**, never because data was added.

Two functions, in that order:

* :func:`propose` ranks the candidate histories the domain does not support by how much they would add: first the
  ones furthest from everything already seen, and spread out among themselves so five candidates are five
  experiments rather than five copies of one;
* :func:`expand_after_validation` extends the domain with the results of running them, and refuses evidence that is
  not independent or that failed its own criterion. A path that stays unsupported after the run is kept as evidence
  and still does not support anything.

The distance is the domain's own metric, on the domain's own normalised states, so the proposal and the verdict agree
on what "far" means. Nothing here runs a solver: the caller does that between the two calls, which is deliberate --
the expansion is a decision about where to spend compute, not a background job that changes a validated domain on its
own.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .history_domain import HistoryAwareDomain, Trajectory, TrajectoryEvidence, trajectory_distance

__all__ = ["ExpansionProposal", "propose", "expand_after_validation", "ExpansionResult"]


@dataclass(frozen=True)
class ExpansionProposal:
    """The candidates worth running next, with the reason each one is on the list."""

    candidates: tuple[Trajectory, ...]
    scores: tuple[float, ...]                  # normalised distance to the nearest known path
    verdicts: tuple[dict, ...]
    missing_budget: int = 0                    # candidates the pool did not have enough of

    def render(self) -> str:
        lines = [f"{len(self.candidates)} candidate path(s) proposed, furthest first"]
        for i, (score, verdict) in enumerate(zip(self.scores, self.verdicts, strict=True), 1):
            lines.append(f"  {i}. distance {score:.3f} to the nearest known path -- "
                         f"{verdict['status']} ({verdict['reason']})")
        if self.missing_budget:
            lines.append(f"  the pool ran out: {self.missing_budget} more candidate(s) were asked for than exist")
        return "\n".join(lines)


@dataclass(frozen=True)
class ExpansionResult:
    """A new domain, and the bookkeeping of what supported it."""

    domain: HistoryAwareDomain
    accepted: tuple[TrajectoryEvidence, ...]
    refused: tuple[TrajectoryEvidence, ...]
    reasons: tuple[str, ...]

    def render(self) -> str:
        lines = [f"domain extended with {len(self.accepted)} validated path(s), {len(self.refused)} refused"]
        lines += [f"  refused: {reason}" for reason in self.reasons]
        return "\n".join(lines)


def _distance_to_known(domain: HistoryAwareDomain, candidate: Trajectory) -> float:
    known = list(domain.training) + [e.trajectory for e in domain.evidence]
    if not known:
        return float("inf")
    normalized = domain._normalized(candidate)  # noqa: SLF001 - same metric, same normalisation, by design
    return min(trajectory_distance(normalized, domain._normalized(t), domain.policy.metric)  # noqa: SLF001
               for t in known)


def propose(domain: HistoryAwareDomain, candidates: Sequence[Trajectory], *, budget: int = 5,
            diversity: float = 0.5) -> ExpansionProposal:
    """Choose up to ``budget`` unsupported candidates, maximising distance and keeping them apart.

    ``diversity`` is the weight of the penalty for proposing something close to a candidate already chosen: 0 picks
    the ``budget`` furthest paths even if they are near-duplicates, 1 requires each new pick to be at least as far
    from its nearest pick as from the evidence.
    """
    if budget < 1:
        raise ValueError("budget must be at least 1")
    scored = []
    for candidate in candidates:
        verdict = domain.assess(candidate)
        if verdict["status"] == "EMPIRICALLY_SUPPORTED":
            continue
        scored.append((_distance_to_known(domain, candidate), candidate, verdict))
    scored.sort(key=lambda item: item[0], reverse=True)

    chosen: list[tuple[float, Trajectory, dict]] = []
    for distance, candidate, verdict in scored:
        if len(chosen) >= budget:
            break
        if chosen:
            near = min(trajectory_distance(domain._normalized(candidate),  # noqa: SLF001
                                           domain._normalized(other), domain.policy.metric)
                       for _, other, _ in chosen)
            if near < diversity * distance:
                continue
        chosen.append((distance, candidate, verdict))
    missing = max(0, budget - len(chosen)) if len(scored) < budget else 0
    return ExpansionProposal(candidates=tuple(c for _, c, _ in chosen), scores=tuple(d for d, _, _ in chosen),
                             verdicts=tuple(v for _, _, v in chosen), missing_budget=missing)


def expand_after_validation(domain: HistoryAwareDomain, results: Sequence[TrajectoryEvidence]) -> ExpansionResult:
    """Extend a domain with the evidence of runs that were actually validated.

    ``results`` must carry independent evidence with a reference: an observation that is not independent, or that
    carries no reference, cannot support a domain, and is refused here with the reason rather than silently dropped.
    A run whose errors exceed the domain's tolerances is **kept as evidence** -- it is a real comparison, and it is
    what makes the local region properly unsupported -- but it does not enlarge the validated part.
    """
    accepted, refused, reasons = [], [], []
    for evidence in results:
        if not evidence.reference_id:
            refused.append(evidence)
            reasons.append("no reference: an observation without one cannot support a domain")
            continue
        if not evidence.independent:
            refused.append(evidence)
            reasons.append(f"{evidence.reference_id}: not an independent comparison")
            continue
        accepted.append(evidence)
    if not accepted:
        return ExpansionResult(domain=domain, accepted=(), refused=tuple(refused), reasons=tuple(reasons))
    extended = domain.extend(accepted).with_training([*domain.training, *(e.trajectory for e in accepted)])
    failing = [e for e in accepted if not domain._passes(e)]  # noqa: SLF001 - the domain's own criterion
    reasons += [f"{e.reference_id}: kept as evidence but outside the policy tolerances, so the region stays "
                "unsupported" for e in failing]
    return ExpansionResult(domain=extended, accepted=tuple(accepted), refused=tuple(refused), reasons=tuple(reasons))
