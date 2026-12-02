"""Automatic domain expansion: proposing the next experiments, and refusing to grow the domain without evidence."""
import pytest

from pinneapple_veriphysics.domain_expansion import expand_after_validation, propose
from pinneapple_veriphysics.history_domain import (
    HistoryAwareDomain,
    HistoryPolicy,
    Trajectory,
    TrajectoryEvidence,
)

MONOTONIC = Trajectory.from_array([[i * 0.1, i * 0.1] for i in range(11)])
PING_PONG = Trajectory.from_array([[0.5, 0.5], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8],
                                   [0.2, 0.2], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8], [1.0, 1.0]])
FAR = Trajectory.from_array([[0.9, 0.1], [0.95, 0.15], [0.99, 0.2]])


def _domain() -> HistoryAwareDomain:
    policy = HistoryPolicy(reference_tol=0.05, physics_tols=(0.01,), uncertainty_tol=0.1,
                           state_radius=0.3, history_radius=0.1, metric="dtw")
    evidence = TrajectoryEvidence(MONOTONIC, "v1", "uniaxial", True, 0.01, (0.001,), 0.02)
    return HistoryAwareDomain({"eps": (0.0, 1.0), "p": (0.0, 1.0)}, "v1", policy, [MONOTONIC], [evidence])


def test_only_unsupported_paths_are_proposed_furthest_first():
    proposal = propose(_domain(), [MONOTONIC, PING_PONG, FAR], budget=5)
    statuses = {v["status"] for v in proposal.verdicts}
    assert statuses == {"UNSUPPORTED"}
    assert len(proposal.candidates) == 2                 # the supported path is not proposed
    assert list(proposal.scores) == sorted(proposal.scores, reverse=True)
    assert proposal.candidates[0] == FAR                 # furthest from everything known


def test_the_budget_is_respected_and_the_shortfall_is_reported():
    proposal = propose(_domain(), [PING_PONG], budget=5)
    assert len(proposal.candidates) == 1 and proposal.missing_budget > 0
    with pytest.raises(ValueError, match="budget"):
        propose(_domain(), [PING_PONG], budget=0)


def test_diversity_keeps_the_proposal_from_offering_the_same_experiment_twice():
    twin = Trajectory.from_array([[x + 1e-6, y + 1e-6] for x, y in PING_PONG])
    greedy = propose(_domain(), [PING_PONG, twin], budget=2, diversity=0.0)
    spread = propose(_domain(), [PING_PONG, twin], budget=2, diversity=1.0)
    assert len(greedy.candidates) == 2
    assert len(spread.candidates) == 1                   # the second is a copy, not a new experiment


def test_expansion_requires_independent_evidence_with_a_reference():
    domain = _domain()
    anonymous = TrajectoryEvidence(PING_PONG, "v1", "", True, 0.01, (0.001,), 0.02)
    not_independent = TrajectoryEvidence(PING_PONG, "v1", "cyclic", False, 0.01, (0.001,), 0.02)
    result = expand_after_validation(domain, [anonymous, not_independent])
    assert result.accepted == () and len(result.refused) == 2
    assert "no reference" in result.reasons[0] and "not an independent comparison" in result.reasons[1]
    assert result.domain is domain                      # nothing changed


def test_validated_evidence_enlarges_the_domain_and_a_failed_one_does_not():
    domain = _domain()
    good = TrajectoryEvidence(PING_PONG, "v1", "cyclic", True, 0.01, (0.001,), 0.02)
    extended = expand_after_validation(domain, [good])
    assert extended.domain.assess(PING_PONG)["status"] == "EMPIRICALLY_SUPPORTED"

    weak = TrajectoryEvidence(PING_PONG, "v1", "cyclic-weak", True, 0.5, (0.001,), 0.02)
    kept = expand_after_validation(domain, [weak])
    assert kept.accepted == (weak,)                     # the comparison happened, so it is evidence
    assert kept.domain.assess(PING_PONG)["status"] == "UNSUPPORTED"
    assert any("outside the policy tolerances" in reason for reason in kept.reasons)


def test_the_domain_is_not_mutated_by_an_expansion():
    domain = _domain()
    expand_after_validation(domain, [TrajectoryEvidence(PING_PONG, "v1", "cyclic", True, 0.01, (0.001,), 0.02)])
    assert domain.assess(PING_PONG)["status"] == "UNSUPPORTED"


def test_the_proposal_prints_what_it_would_run_next():
    text = propose(_domain(), [PING_PONG, FAR], budget=2).render()
    assert "furthest first" in text and "distance" in text
