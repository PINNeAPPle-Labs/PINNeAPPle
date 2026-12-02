"""History-aware domain: states, paths and the difference between the two when the model has memory."""
import numpy as np
import pytest

from pinneapple_veriphysics.history_domain import (
    HistoryAwareDomain,
    HistoryPolicy,
    Trajectory,
    TrajectoryEvidence,
    dtw_distance,
    frechet_distance,
    rms_distance,
    trajectory_distance,
)

# (strain, plastic strain): the two variables of a small-strain elastoplastic state
MONOTONIC = Trajectory.from_array([[i * 0.1, i * 0.1] for i in range(11)])
# same states visited, same final state, different order: a loading history the evidence never covered
PING_PONG = Trajectory.from_array([[0.5, 0.5], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8],
                                   [0.2, 0.2], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8], [1.0, 1.0]])


def _domain(evidence_error: float = 0.01, min_neighbors: int = 1, **policy) -> HistoryAwareDomain:
    limits = dict(reference_tol=0.05, physics_tols=(0.01,), uncertainty_tol=0.1,
                  state_radius=0.3, history_radius=0.1, min_neighbors=min_neighbors)
    limits.update(policy)
    evidence = TrajectoryEvidence(MONOTONIC, "v1", "ref-mono", True, evidence_error, (0.001,), 0.02)
    return HistoryAwareDomain({"eps": (0.0, 1.0), "p": (0.0, 1.0)}, "v1", HistoryPolicy(**limits),
                              [MONOTONIC], [evidence])


def test_the_same_final_state_does_not_mean_the_same_trust():
    domain = _domain()
    assert MONOTONIC[-1] == PING_PONG[-1] == (1.0, 1.0)
    assert domain.assess(MONOTONIC)["status"] == "EMPIRICALLY_SUPPORTED"
    verdict = domain.assess(PING_PONG)
    assert verdict["status"] == "UNSUPPORTED" and verdict["reason"] == "history_coverage_gap"


def test_metrics_agree_on_identity_and_differ_on_time_warping():
    assert dtw_distance(MONOTONIC, MONOTONIC) == 0.0
    assert frechet_distance(MONOTONIC, MONOTONIC) == 0.0
    assert rms_distance(MONOTONIC, MONOTONIC) == 0.0
    fast = Trajectory.from_array([[i * 0.05, i * 0.05] for i in range(21)])     # the same loading, twice as slow
    assert dtw_distance(MONOTONIC, fast) < 0.05              # a different sampling rate is not a different path
    assert frechet_distance(MONOTONIC, fast) > 0.0           # the leash has to cover the sampling difference
    assert dtw_distance(MONOTONIC, PING_PONG) > 5.0 * dtw_distance(MONOTONIC, fast)
    assert frechet_distance(MONOTONIC, PING_PONG) > frechet_distance(MONOTONIC, fast)
    with pytest.raises(ValueError, match="equal length"):
        rms_distance(MONOTONIC, fast)
    with pytest.raises(ValueError, match="metric must be"):
        trajectory_distance(MONOTONIC, fast, "cosine")


def test_outside_the_bounds_reports_the_first_state_that_leaves_them():
    domain = _domain()
    verdict = domain.assess(Trajectory.from_array([[0.1, 0.1], [1.4, 0.2]]))
    assert verdict == {"status": "UNSUPPORTED", "reason": "outside_training_bounds", "index": 1}


def test_a_changed_state_schema_is_refused_by_name():
    assert _domain().assess(Trajectory.from_array([[0.1]]))["reason"] == "parameter_schema_changed"


def test_a_step_larger_than_the_declared_transition_is_inadmissible():
    domain = _domain(max_transition=0.2)
    verdict = domain.assess(PING_PONG)
    assert verdict["reason"] == "inadmissible_transition" and verdict["index"] == 0
    assert verdict["value"] > verdict["threshold"]


def test_evidence_that_failed_its_own_checks_does_not_support_anything():
    assert _domain(evidence_error=0.5).assess(MONOTONIC)["reason"] == "local_failed_or_missing_evidence"


def test_one_neighbour_is_not_enough_when_the_policy_asks_for_two():
    assert _domain(min_neighbors=2).assess(MONOTONIC)["reason"] == "insufficient_history_evidence"


def test_prefixes_say_where_the_domain_stops_supporting_the_path():
    domain = _domain()
    assert {v["status"] for v in domain.assess_prefixes(MONOTONIC)} == {"EMPIRICALLY_SUPPORTED"}
    assert domain.first_unsupported(MONOTONIC) is None
    outside = Trajectory.from_array([[0.0, 0.0], [0.1, 0.1], [1.5, 0.2]])
    # a path is compared from the start of its own history: a query that begins elsewhere is not covered
    assert domain.first_unsupported(Trajectory.from_array([[0.1, 0.1], [0.2, 0.2]])) == 0
    assert domain.first_unsupported(outside) == 2
    assert domain.first_unsupported(PING_PONG) == 0


def test_extend_and_with_training_return_new_snapshots():
    domain = _domain()
    extra = TrajectoryEvidence(PING_PONG, "v1", "ref-ping", True, 0.01, (0.001,), 0.02)
    assert domain.assess(PING_PONG)["status"] == "UNSUPPORTED"
    # evidence alone is not enough: the path also has to be one the model saw
    assert domain.extend([extra]).assess(PING_PONG)["reason"] == "history_coverage_gap"
    assert domain.assess(PING_PONG)["status"] == "UNSUPPORTED"        # the original is untouched
    # coverage alone is not enough either: it has to have been checked
    assert domain.with_training([MONOTONIC, PING_PONG]).assess(PING_PONG)["reason"] == \
        "insufficient_history_evidence"
    both = domain.with_training([MONOTONIC, PING_PONG]).extend([extra])
    assert both.assess(PING_PONG)["status"] == "EMPIRICALLY_SUPPORTED"


def test_prioritize_lists_only_what_the_evidence_does_not_support():
    domain = _domain()
    listed = domain.prioritize([MONOTONIC, PING_PONG])
    assert [verdict["reason"] for _, verdict in listed] == ["history_coverage_gap"]


def test_evidence_for_another_model_or_check_schema_is_refused():
    with pytest.raises(ValueError, match="different model"):
        HistoryAwareDomain({"eps": (0.0, 1.0), "p": (0.0, 1.0)}, "v1",
                           HistoryPolicy(0.05, (0.01,), 0.1, 0.3, 0.1), [MONOTONIC],
                           [TrajectoryEvidence(MONOTONIC, "v2", "ref", True, 0.01, (0.001,), 0.02)])
    with pytest.raises(ValueError, match="physics check schema"):
        HistoryAwareDomain({"eps": (0.0, 1.0), "p": (0.0, 1.0)}, "v1",
                           HistoryPolicy(0.05, (0.01, 0.02), 0.1, 0.3, 0.5), [MONOTONIC],
                           [TrajectoryEvidence(MONOTONIC, "v1", "ref", True, 0.01, (0.001,), 0.02)])


def test_policy_and_trajectory_validation():
    with pytest.raises(ValueError, match="metric must be"):
        HistoryPolicy(0.05, (0.01,), 0.1, 0.3, 0.5, metric="cosine")
    with pytest.raises(ValueError, match="positive state and history radii"):
        HistoryPolicy(0.05, (0.01,), 0.1, 0.0, 0.5)
    with pytest.raises(ValueError, match="max_transition"):
        HistoryPolicy(0.05, (0.01,), 0.1, 0.3, 0.5, max_transition=-1.0)
    with pytest.raises(ValueError, match="state 1 has"):
        Trajectory.from_array([[0.0, 0.0], [1.0]])
    with pytest.raises(ValueError, match="non-finite"):
        Trajectory.from_array([[np.nan, 0.0]])
    with pytest.raises(ValueError, match="at least one state"):
        Trajectory(())
