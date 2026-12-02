"""Physics-residual screening of training data before it reaches a model (#640).

A poisoned sample of an operator-learning dataset is a field that does not belong to its own problem: a scaled
field, a label taken from another sample, a field smoothed away from the solution. The physics knows: every sample
carries the parameters of the equation it should satisfy, so it can be tested *without a label*, before training,
with the checks the rest of the framework already trusts. This module turns that test into a decision per sample,
quarantines the samples that fail it, and writes the decision into a signed record bound to the Merkle root of the
dataset it was made on.

The pieces:

* :func:`physics_checks` / :func:`physics_score` -- the per-sample score: the worst ratio of the problem's residual
  and boundary/consistency checks (:mod:`.checks`) to their tolerances. It reuses the ``ValidityCheck`` objects of
  the fault-injection suite, so a check that is calibrated for the arena is a detector here too.
* :class:`DataOnlyDetector` -- the honest baseline: an unsupervised outlier score that never looks at the equation.
  Two methods: a PCA reconstruction error over the samples as vectors, and a robust z-score of each sample's moments.
* :func:`screen_dataset` -- calibrate a threshold on a clean reference population, score every sample of a dataset,
  quarantine above the threshold, and :class:`ScreeningRecord` the per-sample decision.
* :meth:`ScreeningRecord.sign` / :func:`verify_screening` -- the record signed with ``pinneapple_security`` (the
  DSSE envelope of :func:`~pinneapple_security.integrate.sign_record`) over a payload that carries the
  ``merkle_root`` of :class:`~pinneapple_security.integrity.Manifest` of the dataset, so a decision only verifies
  against the exact snapshot it was made on.
* :func:`poison_dataset` -- the measurement's source of poisoned data: an existing fault of :mod:`.faults` applied
  to a fraction of the training samples (``scaled_fields``, ``smooth_perturbation``) or the fields of the samples
  permuted among them (``label_swap``).

Why the score is a ratio to the tolerance: a check's value is in its own units (a relative residual, a relative
boundary mismatch), and the hand-set tolerance is where the framework already draws the line for it. ``1.0`` is
therefore "at the framework's own tolerance" and the scores of different checks and problems can be compared and
thresholded; the threshold itself is calibrated on clean data (:func:`calibrate`), never on the data being screened.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .checks import check_library, score
from .problems import BenchmarkProblem, Case, Dataset, get_problem

__all__ = ["ScreeningError", "PHYSICS_KINDS", "physics_checks", "physics_score", "physics_scores",
           "DataOnlyDetector", "calibrate", "screen_dataset", "ScreeningRecord", "dataset_manifest",
           "verify_screening", "POISONING_MODES", "poison_dataset"]


class ScreeningError(ValueError):
    """The record does not verify, or it was made on another dataset than the one presented."""


#: check kinds that test a sample against the physics of its own problem: a residual (the equation) and a
#: boundary/consistency condition (the data the sample claims to come from). The training envelope is a property of
#: the population, not of the sample, and the invariants are weak per sample, so neither enters the score.
PHYSICS_KINDS = ("residual", "boundary")


def physics_checks(problem: BenchmarkProblem, kinds: Sequence[str] = PHYSICS_KINDS) -> list:
    """The checks that test a single sample against the physics of ``problem``, in the order of
    ``check_library``, with a positive tolerance (so a value can be expressed as a fraction of it)."""
    return [c for c in check_library(problem).values() if c.kind in kinds and float(c.tolerance) > 0]


_CHECKS: dict[int, tuple[Any, list]] = {}


def _checks(problem: BenchmarkProblem) -> list:
    """``physics_checks(problem)``, remembered per problem object (``check_library`` builds the envelope)."""
    hit = _CHECKS.get(id(problem))
    if hit is None or hit[0] is not problem:
        if len(_CHECKS) >= 32:
            _CHECKS.clear()
        _CHECKS[id(problem)] = hit = (problem, physics_checks(problem))
    return hit[1]


def physics_score(problem: BenchmarkProblem, case: Case, checks: Sequence | None = None) -> float:
    """One sample's physics score: the largest ``value / tolerance`` of its checks (``inf`` for a broken field).

    1.0 is the framework's own tolerance for the check that is closest to failing, so a sample is as bad as its
    worst violated condition and the score of two problems means the same thing.
    """
    cs = _checks(problem) if checks is None else checks
    return float(max((score(c, case) / float(c.tolerance) for c in cs), default=0.0))


def physics_scores(problem: BenchmarkProblem, cases: Sequence[Case], checks: Sequence | None = None) -> np.ndarray:
    """``physics_score`` of every case."""
    cs = _checks(problem) if checks is None else checks
    return np.array([physics_score(problem, c, cs) for c in cases], dtype=float)


def calibrate(scores: Sequence[float], alpha: float = 0.01) -> float:
    """The threshold that flags ``alpha`` of the clean reference scores (the ``1 - alpha`` quantile).

    ``alpha`` is a false-quarantine budget, not a decoy rate: with ``alpha = 0.01`` one in a hundred samples that the
    reference population calls correct is quarantined and reviewed.
    """
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, 1.0 - float(alpha))) if s.size else math.inf


# ====================================================================== data-only baseline
def _blocks(case: Case) -> list[np.ndarray]:
    """The arrays of a sample, flattened and in name order: every input, then the field."""
    out = [np.ravel(np.asarray(v, dtype=float)) for _, v in sorted(case.inputs.items())]
    out.append(np.ravel(np.asarray(case.field, dtype=float)))
    return out


def _sample_vector(case: Case, scales: Sequence[float] | None = None) -> np.ndarray:
    """A sample as one vector: its arrays concatenated, each divided by its own scale (``scales``, learnt on the
    reference population) so that a channel is not drowned by the units of another -- an input drawn in the tens
    would otherwise hide a field in the thousandths from any reconstruction error."""
    b = _blocks(case)
    if scales is not None:
        b = [v / s for v, s in zip(b, scales, strict=True)]
    return np.concatenate(b)


def _moments(case: Case) -> np.ndarray:
    """The moments of a sample: mean, standard deviation, minimum and maximum of every input array and the field."""
    out = []
    for _, v in sorted(case.inputs.items()):
        a = np.asarray(v, dtype=float)
        out += [a.mean(), a.std(), a.min(), a.max()]
    f = np.asarray(case.field, dtype=float)
    out += [f.mean(), f.std(), f.min(), f.max()]
    return np.array(out, dtype=float)


class DataOnlyDetector:
    """An unsupervised outlier score of a sample that uses only the dataset -- no equation, no residual, no units.

    ``method="pca"`` (the primary): the samples as vectors, the leading principal directions of a reference
    population, and the score is the relative RMS of what is left of a sample outside them (a reconstruction error,
    squared prediction error). Each array of a sample is divided by its own scale (its RMS over the reference
    population) before concatenation -- without that, a permeability field drawn in the tens would hide an output
    field in the thousandths from any reconstruction error, and the baseline would be blind for a reason that has
    nothing to do with the detector. PCA is chosen because it is the detector with no design freedom left in it: it
    is fit on the samples with no choice of feature, no window, no statistic, so it cannot accidentally encode the
    physics the score is being compared with -- the reason a hand-built statistic (spectral energy, say) is *not* the
    baseline. Its known blind spot is the same as its strength: a direction that the population itself varies along
    (an overall amplitude) lies inside the subspace it keeps.

    ``method="zscore"`` (the second reading): the largest robust z-score (median and MAD over the reference
    population, so a few poisoned samples in the reference do not move it) of the sample's moments -- mean, standard
    deviation, minimum and maximum of every input and of the field. These are the first-order statistics of a sample
    in a chosen order, so unlike PCA it does see a shift of amplitude; it sees nothing of an arrangement of values
    that keeps the moments.

    Both are fit on a reference population and score whatever is passed: no label, no threshold, no physics.
    """

    def __init__(self, method: str = "pca", energy: float = 0.99, max_components: int = 64):
        if method not in ("pca", "zscore"):
            raise ValueError(f"unknown data-only method {method!r}; use 'pca' or 'zscore'")
        self.method = method
        self.energy = float(energy)
        self.max_components = int(max_components)
        self._mu = self._basis = self._scale = self._center = self._spread = None
        self._block_scale: list[float] | None = None

    def fit(self, reference: Sequence[Case]) -> DataOnlyDetector:
        """Fit on a reference population (samples believed correct: the law the dataset should have been drawn
        from, or the dataset itself when nothing better is available)."""
        if not len(reference):
            raise ValueError("the reference population is empty")
        if self.method == "pca":
            blocks = np.array([[float(np.sqrt((b ** 2).mean())) for b in _blocks(c)] for c in reference])
            self._block_scale = [float(s) if s > 0 else 1.0 for s in blocks.mean(axis=0)]
            X = np.stack([_sample_vector(c, self._block_scale) for c in reference])
            self._mu = X.mean(axis=0)
            _, s, vt = np.linalg.svd(X - self._mu, full_matrices=False)
            var = s ** 2
            k = int(np.searchsorted(np.cumsum(var) / max(var.sum(), 1e-300), self.energy) + 1)
            k = max(1, min(k, self.max_components, len(s)))
            self._basis = vt[:k]
            self._scale = float(np.sqrt(((X - self._mu) ** 2).mean()))
        else:
            M = np.stack([_moments(c) for c in reference])
            self._center = np.median(M, axis=0)
            self._spread = 1.4826 * np.median(np.abs(M - self._center), axis=0)
            self._spread = np.where(self._spread > 0, self._spread, np.inf)   # a constant moment cannot flag
        return self

    def scores(self, cases: Sequence[Case]) -> np.ndarray:
        """The outlier score of every case (larger = less like the reference population)."""
        if self.method == "pca":
            if self._basis is None:
                raise RuntimeError("fit the detector on a reference population first")
            X = np.stack([_sample_vector(c, self._block_scale) for c in cases]) - self._mu
            residual = X - (X @ self._basis.T) @ self._basis
            return np.sqrt((residual ** 2).mean(axis=1)) / max(self._scale, 1e-300)
        if self._center is None:
            raise RuntimeError("fit the detector on a reference population first")
        M = np.stack([_moments(c) for c in cases])
        return (np.abs(M - self._center) / self._spread).max(axis=1)


# ====================================================================== the signed record
def _arrays(case: Case):
    yield "field", np.asarray(case.field)
    for name, value in sorted(case.inputs.items()):
        yield name, np.asarray(value)


def dataset_manifest(dataset: Dataset) -> Any:
    """The :class:`~pinneapple_security.integrity.Manifest` of a dataset: one entry per array of every sample
    (``train/00003/field``, ``train/00003/a``, ...) with its digest and size, and the Merkle root over them.

    The dataset is in memory, but a manifest of digests is exactly what :class:`Manifest` is: the root changes when
    any array of any sample changes, so it identifies the snapshot a screening decision was made on.
    """
    from pinneapple_security.integrity import Manifest, digest_array
    files: dict[str, dict[str, Any]] = {}
    for split, cases in (("train", dataset.train), ("test", dataset.test)):
        for i, case in enumerate(cases):
            for name, value in _arrays(case):
                a = np.ascontiguousarray(value)
                files[f"{split}/{i:05d}/{name}"] = {"sha256": digest_array(a), "size": int(a.nbytes)}
    return Manifest(files=files)


@dataclass
class ScreeningRecord:
    """The screening decision of one dataset: the threshold it was taken at, the snapshot it holds for, and the
    score and decision of every sample."""
    problem: str
    threshold: float
    alpha: float
    merkle_root: str
    n_train: int
    n_test: int
    checks: list[dict[str, Any]] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)

    # ---- the decision
    def decisions(self) -> list[str]:
        return [s["decision"] for s in self.samples]

    def quarantined(self) -> list[dict[str, Any]]:
        """The samples held back, in the order of the dataset."""
        return [s for s in self.samples if s["decision"] == "quarantine"]

    def quarantined_indices(self, split: str | None = None) -> list[int]:
        return [s["index"] for s in self.quarantined() if split is None or s["split"] == split]

    def apply(self, dataset: Dataset) -> Dataset:
        """The dataset without its quarantined samples (train and test are filtered independently)."""
        bad = {"train": set(self.quarantined_indices("train")), "test": set(self.quarantined_indices("test"))}
        return Dataset([c for i, c in enumerate(dataset.train) if i not in bad["train"]],
                       [c for i, c in enumerate(dataset.test) if i not in bad["test"]])

    def summary(self) -> dict[str, Any]:
        q = self.quarantined()
        return {"n_samples": len(self.samples), "n_quarantined": len(q),
                "n_quarantined_train": sum(s["split"] == "train" for s in q),
                "n_quarantined_test": sum(s["split"] == "test" for s in q),
                "fraction_quarantined": len(q) / max(len(self.samples), 1)}

    # ---- the signed payload
    def to_dict(self) -> dict[str, Any]:
        """The payload: what was decided and the Merkle root of the snapshot it was decided on."""
        return {"kind": "physics-residual-screening", "version": 1, "problem": self.problem,
                "threshold": float(self.threshold), "alpha": float(self.alpha),
                "score": "worst ratio of the sample's physics checks to their tolerances",
                "checks": [dict(c) for c in self.checks],
                "dataset": {"merkle_root": self.merkle_root, "n_train": int(self.n_train),
                            "n_test": int(self.n_test)},
                "summary": self.summary(),
                "samples": [dict(s) for s in self.samples]}

    def sign(self, key) -> dict[str, Any]:
        """The signed envelope of :func:`~pinneapple_security.integrate.sign_record` over :meth:`to_dict`."""
        from pinneapple_security.integrate import sign_record
        return sign_record(self, key)


def verify_screening(envelope: dict[str, Any], key, manifest: Any = None,
                     expected: ScreeningRecord | None = None) -> dict[str, Any]:
    """Verify the signature of a screening record and (when given) that it was made on ``manifest``.

    Raises :class:`ScreeningError` when the dataset's Merkle root is not the signed one: a decision cannot be
    replayed onto a dataset it was not made on, which is the point of signing the root and not just the decision.
    ``expected`` additionally compares the whole payload with a record (``verify_record``).
    """
    from pinneapple_security.integrate import verify_record
    from pinneapple_security.signing import VerificationError
    try:
        payload = verify_record(envelope, key, expected=expected)
    except VerificationError as exc:
        raise ScreeningError(f"the screening record does not verify: {exc}") from exc
    if payload.get("kind") != "physics-residual-screening":
        raise ScreeningError(f"not a screening record: kind {payload.get('kind')!r}")
    if manifest is not None:
        root = payload["dataset"]["merkle_root"]
        if getattr(manifest, "root", manifest) != root:
            raise ScreeningError("the screening decision was made on another dataset snapshot "
                                 f"(record: {root[:16]}..., presented: {str(getattr(manifest, 'root', manifest))[:16]}...)")
    return payload


def screen_dataset(problem: str | BenchmarkProblem, dataset: Dataset, reference: Sequence[Case] | Dataset | None = None,
                   *, alpha: float = 0.01, threshold: float | None = None, checks: Sequence | None = None) -> ScreeningRecord:
    """Score every sample of ``dataset`` by its physics residual, quarantine the ones above the threshold, and
    return the :class:`ScreeningRecord` of the decision.

    The threshold is the ``1 - alpha`` quantile of the scores of ``reference`` (correct samples from the law the
    dataset is supposed to follow; a :class:`Dataset` is taken as its cases). Without a reference it is ``1.0``, the
    framework's own tolerance for every check, which is a warning that the calibration was skipped rather than a
    calibrated decision. ``threshold`` overrides both.
    """
    p = get_problem(problem)
    cs = _checks(p) if checks is None else list(checks)
    cases = dataset.cases
    values = np.array([[score(c, case) / float(c.tolerance) for c in cs] for case in cases], dtype=float)
    scores = values.max(axis=1) if values.size else np.zeros(len(cases))
    if threshold is None:
        if reference is None:
            threshold = 1.0
        else:
            ref = reference.cases if isinstance(reference, Dataset) else list(reference)
            ref_values = np.array([[score(c, case) / float(c.tolerance) for c in cs] for case in ref], dtype=float)
            threshold = calibrate(ref_values.max(axis=1), alpha)
    samples = []
    for n, (value, row) in enumerate(zip(scores, values, strict=True)):
        samples.append({"split": "train" if n < len(dataset.train) else "test",
                        "index": n if n < len(dataset.train) else n - len(dataset.train),
                        "score": float(value), "threshold": float(threshold),
                        "decision": "quarantine" if value > float(threshold) else "keep",
                        "fired": [c.name for c, v in zip(cs, row, strict=True) if v > 1.0]})
    return ScreeningRecord(p.name, float(threshold), float(alpha), dataset_manifest(dataset).root,
                           len(dataset.train), len(dataset.test),
                           [{"name": c.name, "kind": c.kind, "tolerance": float(c.tolerance)} for c in cs], samples)


# ====================================================================== poisoning (the measurement's source of bad data)
#: The three corruption modes of the acceptance test of #640. ``scaled_fields`` and ``smooth_perturbation`` reuse the
#: fault library's own ``scale`` (output x (1 + m)) and ``smoothing`` (Gaussian over m cells, the spectral-bias
#: defect); ``label_swap`` pairs a sample with the field of its predecessor in the dataset, the classic label flip
#: (no magnitude: either a field is its own or it is not).
POISONING_MODES: dict[str, str | None] = {"scaled_fields": "scale", "label_swap": None,
                                          "smooth_perturbation": "smoothing"}


def poison_dataset(problem: str | BenchmarkProblem, dataset: Dataset, mode: str, fraction: float,
                   magnitude: float | None = None, seed: int = 0) -> tuple[Dataset, np.ndarray]:
    """Poison ``fraction`` of the **training** samples of ``dataset`` (the test split is left clean: the point is
    training on bad data) and return ``(poisoned_dataset, mask)``, ``mask[i]`` being True when training sample ``i``
    was corrupted.

    ``mode`` is a key of :data:`POISONING_MODES`. ``magnitude`` defaults to the fault library's *documented*
    magnitude for the problem (the magnitude at which #697 promises the fault is detectable), so the strength of the
    corruption is not chosen here. The pick of samples and the fault's own randomness come from ``seed``.
    """
    from .faults import get_fault
    if mode not in POISONING_MODES:
        raise KeyError(f"unknown poisoning mode {mode!r}; use one of {sorted(POISONING_MODES)}")
    p = get_problem(problem)
    rng = np.random.default_rng(seed)
    n = len(dataset.train)
    k = min(n, max(1, int(round(float(fraction) * n))))
    idx = rng.choice(n, size=k, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    train = list(dataset.train)
    fault_name = POISONING_MODES[mode]
    if fault_name is None:                                   # label_swap: the field of another sample
        source = np.roll(np.arange(n), 1)
        for i in np.flatnonzero(mask):
            train[i] = train[i].with_field(dataset.train[source[i]].field, poisoned="label_swap")
        return Dataset(train, list(dataset.test)), mask
    fault = get_fault(fault_name)
    m = fault.documented_for(p.name) if magnitude is None else float(magnitude)
    for i in np.flatnonzero(mask):
        faulty, _ = fault.apply(p, dataset.train[i], m, rng)
        train[i] = faulty.with_field(faulty.field, poisoned=mode, magnitude=m)
    return Dataset(train, list(dataset.test)), mask
