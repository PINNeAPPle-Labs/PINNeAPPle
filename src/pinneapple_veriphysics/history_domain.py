"""A validated domain for a model that has memory: states, and the paths that reached them.

:mod:`pinneapple_veriphysics.validated_domain` answers *is this input inside the region where we have measured
evidence?* That is the right question for a steady field and the wrong one for plasticity, fatigue, creep, damage,
batteries or any system whose answer depends on what happened before. There, **two trajectories that end in the same
state can deserve different trust**: one loading path was in the evidence, the other was not.

So the domain is built from trajectories, and a query is a trajectory:

* every state must be inside the declared bounds (:meth:`HistoryAwareDomain.assess`, ``outside_training_bounds``);
* every state must be close to a state the evidence actually covered (``state_coverage_gap``) -- necessary, and not
  sufficient, which is the whole reason this module exists;
* every step must be admissible (``inadmissible_transition``) when the policy declares a largest step;
* the **whole path** must be close to a path the model saw (``history_coverage_gap``) and to an evidence path under
  the declared metric (``insufficient_history_evidence``), and that evidence must itself have passed its reference,
  physics and uncertainty criteria (``local_failed_or_missing_evidence``).

The verdict is an empirical screening criterion, not an error bound: a path inside the validated set is a path on
which the model was *checked*, not a path on which the model is *right*. Distances use the declared scales, and no
marginal range implies validation.

Two trajectory metrics are provided because they answer different questions: :func:`dtw_distance` allows a path to
be traversed at a different speed (the same loading history applied faster, or sampled more finely) and reports the
mean distance along the alignment; :func:`frechet_distance` asks how far apart the two paths are in the sense of the
largest leash between them, which does not average a bad stretch away.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

__all__ = ["Trajectory", "HistoryPolicy", "TrajectoryEvidence", "HistoryAwareDomain", "trajectory_distance",
           "rms_distance", "dtw_distance", "frechet_distance", "METRICS"]

METRICS = ("rms", "dtw", "frechet")


@dataclass(frozen=True)
class Trajectory:
    """An ordered sequence of states. One state is a tuple of floats, in the declared variable order.

    A state may carry controls as well as physical state (temperature, rate, actuator position); what matters is
    that the same order and the same scales are used for the evidence and for the query.
    """

    states: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not self.states:
            raise ValueError("a trajectory needs at least one state")
        width = len(self.states[0])
        if width == 0:
            raise ValueError("a state needs at least one variable")
        for i, s in enumerate(self.states):
            if len(s) != width:
                raise ValueError(f"state {i} has {len(s)} variables, state 0 has {width}")
            if not all(isfinite(x) for x in s):
                raise ValueError(f"state {i} has a non-finite variable")

    @classmethod
    def from_array(cls, values: Sequence[Sequence[float]]) -> Trajectory:
        return cls(tuple(tuple(float(x) for x in row) for row in values))

    def array(self) -> np.ndarray:
        return np.asarray(self.states, dtype=float)

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self):
        return iter(self.states)

    def __getitem__(self, i):
        return self.states[i]

    def prefix(self, n: int) -> Trajectory:
        """The first ``n`` states: what the system has lived through so far."""
        if not 0 < n <= len(self.states):
            raise ValueError(f"prefix length must be in 1..{len(self.states)}, got {n}")
        return Trajectory(self.states[:n])


# ---------------------------------------------------------------------------------------------- metrics
def rms_distance(a: Trajectory, b: Trajectory) -> float:
    """Root mean square state distance, for two paths of the **same** length (a step-by-step comparison)."""
    if len(a) != len(b):
        raise ValueError(f"rms compares paths of equal length; got {len(a)} and {len(b)} -- use dtw or frechet")
    return float(np.sqrt(np.mean(np.sum((a.array() - b.array()) ** 2, axis=1))))


def dtw_distance(a: Trajectory, b: Trajectory) -> float:
    """Dynamic time warping: the **mean** state distance along the cheapest alignment of the two paths.

    Two runs of the same loading history at different rates land close under this metric, which is why it is the
    default. The accumulated cost is divided by the number of matched pairs, so a path sampled twice as finely does
    not read as twice as far -- an accumulated DTW costs more the more states a path has, which would make the
    threshold depend on the sampling rate instead of on the physics. It is not a metric in the mathematical sense
    (no triangle inequality).
    """
    x, y = a.array(), b.array()
    n, m = len(x), len(y)
    cost = np.full((n + 1, m + 1), np.inf)
    length = np.zeros((n + 1, m + 1))
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = float(np.sqrt(np.sum((x[i - 1] - y[j - 1]) ** 2)))
            step = int(np.argmin((cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])))
            prev = ((i - 1, j), (i, j - 1), (i - 1, j - 1))[step]
            cost[i, j] = d + cost[prev]
            length[i, j] = length[prev] + 1.0
    return float(cost[n, m] / max(length[n, m], 1.0))


def frechet_distance(a: Trajectory, b: Trajectory) -> float:
    """Discrete Fréchet distance: the smallest leash that keeps a walk along one path and a walk along the other
    together, state by state. The stricter of the two for a constitutive law, because a slow and a fast run of the
    same loading are *not* the same path to it."""
    x, y = a.array(), b.array()
    n, m = len(x), len(y)
    d = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            d[i, j] = float(np.sqrt(np.sum((x[i] - y[j]) ** 2)))
    ca = np.full((n, m), -1.0)
    ca[0, 0] = d[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d[i, j])
    return float(ca[n - 1, m - 1])


def trajectory_distance(a: Trajectory, b: Trajectory, metric: str = "dtw") -> float:
    if metric == "rms":
        return rms_distance(a, b)
    if metric == "dtw":
        return dtw_distance(a, b)
    if metric == "frechet":
        return frechet_distance(a, b)
    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


# ---------------------------------------------------------------------------------------------- policy
@dataclass(frozen=True)
class HistoryPolicy:
    """What the evidence has to satisfy for a path to count as supported, plus the geometric limits.

    ``state_radius`` and ``history_radius`` are in the normalised units of the declared bounds: 0.1 means a tenth of
    the declared range of a variable. ``max_transition`` is the largest normalised move a single step may make
    between consecutive states, and ``None`` means no transition limit was declared -- which is different from a
    limit that was declared and is met.
    """

    reference_tol: float
    physics_tols: tuple[float, ...]
    uncertainty_tol: float
    state_radius: float
    history_radius: float
    metric: str = "dtw"
    max_transition: float | None = None
    min_neighbors: int = 1

    def __post_init__(self) -> None:
        values = (self.reference_tol, *self.physics_tols, self.uncertainty_tol, self.state_radius,
                  self.history_radius)
        if not self.physics_tols or any(not isfinite(x) or x < 0 for x in values):
            raise ValueError("explicit finite nonnegative tolerances required")
        if self.state_radius <= 0 or self.history_radius <= 0:
            raise ValueError("positive state and history radii required")
        if self.max_transition is not None and not (isfinite(self.max_transition) and self.max_transition > 0):
            raise ValueError("max_transition must be a positive finite number or None")
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {self.metric!r}")
        if self.min_neighbors < 1:
            raise ValueError("min_neighbors must be at least 1")


@dataclass(frozen=True)
class TrajectoryEvidence:
    """One path the model was checked on, with the errors that comparison measured."""

    trajectory: Trajectory
    model_id: str
    reference_id: str
    independent: bool
    reference_error: float
    physics_errors: tuple[float, ...]
    uncertainty: float


# ---------------------------------------------------------------------------------------------- domain
class HistoryAwareDomain:
    """Evidence for a specific ordered state schema and immutable model identifier, over trajectories.

    ``training`` is the set of paths the model saw; ``evidence`` is the (normally smaller) set of paths someone
    actually checked against a reference, with the errors of that comparison. Coverage and evidence are separate on
    purpose: a path can be inside the training cloud and still have no independent comparison to back it.
    """

    def __init__(self, bounds: Mapping[str, tuple[float, float]], model_id: str, policy: HistoryPolicy,
                 training: Sequence[Trajectory], evidence: Sequence[TrajectoryEvidence] = ()):
        self.names = tuple(bounds)
        self.bounds = tuple(tuple(bounds[n]) for n in self.names)
        self.model_id = model_id
        self.policy = policy
        if not model_id or not self.names or any(not isfinite(a) or not isfinite(b) or a >= b
                                                 for a, b in self.bounds):
            raise ValueError("model id and finite nondegenerate bounds required")
        self.training = tuple(training)
        self.evidence = tuple(evidence)
        for trajectory in self.training:
            self._normalize(trajectory)
        for e in self.evidence:
            self._normalize(e.trajectory)
            if e.model_id != model_id:
                raise ValueError("evidence belongs to a different model")
            if len(e.physics_errors) != len(policy.physics_tols):
                raise ValueError("physics check schema mismatch")

    # ---- geometry ----------------------------------------------------------
    def _normalize(self, trajectory: Trajectory) -> np.ndarray:
        arr = trajectory.array()
        if arr.shape[1] != len(self.names):
            raise ValueError(f"trajectory has {arr.shape[1]} variables, the domain declares {len(self.names)} "
                             f"({', '.join(self.names)})")
        low = np.array([a for a, _ in self.bounds])
        high = np.array([b for _, b in self.bounds])
        return (arr - low) / (high - low)

    def _normalized(self, trajectory: Trajectory) -> Trajectory:
        return Trajectory.from_array(self._normalize(trajectory))

    def _passes(self, e: TrajectoryEvidence) -> bool:
        values = (e.reference_error, *e.physics_errors, e.uncertainty)
        limits = (self.policy.reference_tol, *self.policy.physics_tols, self.policy.uncertainty_tol)
        return bool(e.independent and e.reference_id and
                    all(isfinite(v) and 0 <= v <= t for v, t in zip(values, limits, strict=True)))

    # ---- assessment --------------------------------------------------------
    def assess(self, query: Trajectory) -> dict:
        """Screen one trajectory. The keys are stable: ``status`` and ``reason`` are always present.

        ``index`` is the first state at which the query failed, when the failure is positional: an engineer needs
        to know *where* in the history the evidence runs out, not only that it did.
        """
        try:
            q = self._normalize(query)
        except ValueError:
            return {"status": "UNSUPPORTED", "reason": "parameter_schema_changed"}

        if np.any(q < 0.0) or np.any(q > 1.0):
            index = int(np.argmax(np.any((q < 0.0) | (q > 1.0), axis=1)))
            return {"status": "UNSUPPORTED", "reason": "outside_training_bounds", "index": index}

        if self.policy.max_transition is not None:
            steps = np.linalg.norm(np.diff(q, axis=0), axis=1)
            over = np.nonzero(steps > self.policy.max_transition)[0]
            if over.size:
                return {"status": "UNSUPPORTED", "reason": "inadmissible_transition", "index": int(over[0]),
                        "value": float(steps[over[0]]), "threshold": self.policy.max_transition}

        gap = self._state_coverage_gap(q)
        if gap is not None:
            return {"status": "UNSUPPORTED", "reason": "state_coverage_gap", "index": gap}

        q_norm = Trajectory.from_array(q)
        distances = [(trajectory_distance(q_norm, self._aligned(self._normalized(e.trajectory), len(q_norm)), self.policy.metric), e)
                     for e in self.evidence]
        nearby = [(d, e) for d, e in distances if d <= self.policy.history_radius]
        if any(not self._passes(e) for _, e in nearby):
            return {"status": "UNSUPPORTED", "reason": "local_failed_or_missing_evidence"}
        if not self.training or min(trajectory_distance(q_norm, self._aligned(self._normalized(t), len(q_norm)), self.policy.metric)
                                    for t in self.training) > self.policy.history_radius:
            return {"status": "UNSUPPORTED", "reason": "history_coverage_gap"}
        if len({e.reference_id for _, e in nearby}) < self.policy.min_neighbors:
            return {"status": "UNSUPPORTED", "reason": "insufficient_history_evidence"}
        return {"status": "EMPIRICALLY_SUPPORTED", "reason": "local_checks_passed",
                "reference_ids": sorted({e.reference_id for _, e in nearby}),
                "neighbors": len(nearby),
                "distance": min(d for d, _ in nearby)}

    @staticmethod
    def _aligned(trajectory: Trajectory, length: int) -> Trajectory:
        """What the evidence has lived through corresponding to the query.

        A query of *L* states is compared with the first *L* states of each stored trajectory -- the part of the
        evidence that covers the same amount of history -- not with the whole of it. Comparing a prefix against a
        complete path would make a path look unsupported simply because the rest of it has not happened yet.
        """
        return trajectory.prefix(min(length, len(trajectory)))

    def _state_coverage_gap(self, q: np.ndarray) -> int | None:
        """First state further than ``state_radius`` from every state the model was trained on."""
        if not self.training:
            return 0
        states = np.concatenate([self._normalize(t) for t in self.training], axis=0)
        for i, state in enumerate(q):
            nearest = float(np.min(np.linalg.norm(states - state, axis=1)))
            if nearest > self.policy.state_radius:
                return i
        return None

    def assess_prefixes(self, query: Trajectory) -> list[dict]:
        """The verdict after each state: the domain as the system evolves, not only at the end.

        A path can be supported up to step *k* and stop being supported at *k+1*; a deployment that needs the
        answer now needs to know *k*, not the verdict of the whole path.
        """
        verdicts = []
        for n in range(1, len(query) + 1):
            verdict = self.assess(query.prefix(n))
            verdict["index"] = n - 1
            verdicts.append(verdict)
        return verdicts

    def first_unsupported(self, query: Trajectory) -> int | None:
        """Index of the first state at which the domain stops supporting the path, or ``None``."""
        for n in range(1, len(query) + 1):
            if self.assess(query.prefix(n))["status"] != "EMPIRICALLY_SUPPORTED":
                return n - 1
        return None

    def prioritize(self, candidates: Sequence[Trajectory]) -> list[tuple[Trajectory, dict]]:
        """The candidates the evidence does not support, with the reason -- the next solver runs to pay for."""
        out = []
        for trajectory in candidates:
            verdict = self.assess(trajectory)
            if verdict["status"] != "EMPIRICALLY_SUPPORTED":
                out.append((trajectory, verdict))
        return out

    def extend(self, evidence: Sequence[TrajectoryEvidence]) -> HistoryAwareDomain:
        """A new snapshot with more evidence. Failed observations are kept: they are evidence too."""
        return HistoryAwareDomain(dict(zip(self.names, self.bounds, strict=True)), self.model_id,
                                  self.policy, self.training, self.evidence + tuple(evidence))

    def with_training(self, training: Sequence[Trajectory]) -> HistoryAwareDomain:
        """A new snapshot with more paths the model saw. Coverage without evidence is not support."""
        return HistoryAwareDomain(dict(zip(self.names, self.bounds, strict=True)), self.model_id,
                                  self.policy, tuple(training), self.evidence)
