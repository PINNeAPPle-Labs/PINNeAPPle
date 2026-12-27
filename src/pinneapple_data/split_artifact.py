"""The split as an artifact: the indices, the seed, the digest of the data they apply to -- and the normalization.

Why this exists
---------------
:mod:`pinneapple_data.splits` computes a split and returns it. That is enough to train, and it is not enough to
*reproduce* a training: the indices live in memory and die with the process, so the only record of which rows were
held out is the number that came out of the run. The campaign hit exactly this -- four model cards whose dataset
manifest did not mark its split, and whose alarm could not be recalibrated without rebuilding the dataset.

So the split becomes a file. ``split.json`` carries the indices, the method, the seed, the SHA-256 of the dataset it
was made from and the groups it was built on; reading it back gives the same indices to the row and refuses to apply
to a dataset that is not the one it was made for. It also carries the **normalization** statistics, fitted on the
training rows only, for the same reason: a normalizer that is refitted by whoever loads the model is a different
model, and the difference does not show up until the accuracy does.

The four splits the campaign asks for
-------------------------------------
======================  ====================================================================================
``random``              the baseline, and the one that leaks: two conditions of the same body land on both sides
``group``                by geometry, by operation or by case (:func:`derive_groups`), so a group never straddles
``time``                training first, test last, on data that is actually ordered by time (checked, not assumed)
``regime``              whole bands of a dimensionless number, so the test set is a regime, not a scattering
``extrapolation``       one band held out entirely: the question the campaign actually asks of a surrogate
======================  ====================================================================================

Example
-------
    >>> import numpy as np
    >>> from pinneapple_data.split_artifact import SplitArtifact
    >>> artifact = SplitArtifact.make(n=100, method="random", seed=7, digest="abc")     # doctest: +SKIP
    >>> artifact.save("/tmp/split.json")                                               # doctest: +SKIP
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .splits import SplitSpec, _counts, split_indices

__all__ = [
    "SplitArtifact",
    "Normalization",
    "derive_groups",
    "split_by_regime",
    "extrapolation_split",
    "apply_splits",
    "check_no_leakage",
    "operating_domain",
    "DomainReport",
    "SCHEMA",
]

SCHEMA = "pinneapple.split/1"

#: The split names, in the order a reader expects them.
PARTS = ("train", "val", "test")


class SplitError(ValueError):
    """The split does not apply to this data, or it leaks, or it is not the split that was saved."""


# ── groups ──────────────────────────────────────────────────────────────────────────────────────────────────
def derive_groups(kind: str, *, geometry: Sequence[Sequence[float]] | np.ndarray | None = None,
                  operation: Sequence[Sequence[float]] | np.ndarray | None = None,
                  cases: Sequence[str] | None = None, decimals: int = 9) -> np.ndarray:
    """A group id per row, derived from what the row *is* rather than from its position.

    ``kind="geometry"`` groups rows whose geometry features are identical -- the same body under several conditions,
    which is exactly the pair a random split puts on both sides. ``kind="operation"`` does the same for the
    operating-point parameters: the same condition on several bodies. ``kind="case"`` takes the case ids a caller
    already has (a file, a run, a simulation). The values are rounded to ``decimals`` before grouping, because two
    bodies written by different code paths differ in the last float digit and are the same body."""
    if kind == "case":
        if cases is None:
            raise ValueError("kind='case' needs the case ids")
        return np.asarray([str(c) for c in cases])
    if kind not in {"geometry", "operation"}:
        raise ValueError(f"unknown group kind {kind!r}; use geometry, operation or case")
    values = geometry if kind == "geometry" else operation
    if values is None:
        raise ValueError(f"kind={kind!r} needs the {kind} features")
    matrix = np.atleast_2d(np.asarray(values, dtype=np.float64))
    if matrix.ndim != 2:
        raise ValueError(f"{kind} features must be (n_rows, n_features)")
    rounded = np.round(matrix, decimals)
    return np.asarray([hashlib.sha256(row.tobytes()).hexdigest()[:16] for row in np.ascontiguousarray(rounded)])


# ── the artifact ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Normalization:
    """Per-key mean and standard deviation, fitted on the training rows and carried with the split.

    ``std=0`` for a constant column is stored as ``std=1`` with the mean subtracted, so the transform is the identity
    instead of a division by zero -- and the constant is recorded, which is the part that matters when a feature turns
    out to be constant only in the training half."""

    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    fitted_on: str = "train"

    def fit(self, train_rows: Mapping[str, np.ndarray]) -> Normalization:
        stats: dict[str, dict[str, float]] = {}
        for key, values in train_rows.items():
            array = np.asarray(values, dtype=np.float64)
            mean = float(np.mean(array)) if array.size else 0.0
            std = float(np.std(array)) if array.size else 0.0
            stats[key] = {"mean": mean, "std": std if std > 0 else 1.0, "constant": bool(std == 0.0),
                          "count": int(array.size)}
        self.stats = stats
        return self

    def apply(self, key: str, values: np.ndarray) -> np.ndarray:
        if key not in self.stats:
            raise SplitError(f"no normalization for '{key}'; the split was fitted on {sorted(self.stats)}")
        stat = self.stats[key]
        return (np.asarray(values, dtype=np.float64) - stat["mean"]) / stat["std"]

    def to_dict(self) -> dict[str, Any]:
        return {"fitted_on": self.fitted_on, "stats": dict(self.stats)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Normalization:
        if not data:
            return cls()
        return cls(stats={k: dict(v) for k, v in (data.get("stats") or {}).items()},
                   fitted_on=str(data.get("fitted_on", "train")))


@dataclass
class SplitArtifact:
    """A split that can be written down, checked against the data, and read back identical.

    The digest is the one the dataset carries (``PhysicsDataBundle.digest()``), so an artifact applied to another
    dataset is refused rather than silently reshuffled: indices into the wrong data are worse than no indices."""

    indices: dict[str, np.ndarray]
    method: str
    seed: int
    digest: str = ""
    n: int = 0
    groups: str = ""
    reason: str = ""
    scheme: str = SCHEMA
    created_at: str = ""
    normalization: Normalization = field(default_factory=Normalization)
    regimes: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Sorted on the way in, so the artifact in memory and the artifact on disk are the same object: a split is a
        # set of rows per part, and comparing one to the other should not depend on the order they were shuffled in.
        self.indices = {part: np.sort(np.asarray(self.indices.get(part, []), dtype=np.int64)) for part in PARTS}
        if not self.n:
            self.n = int(sum(len(v) for v in self.indices.values()))
        if not self.created_at:
            self.created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # ── construction ──────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def make(cls, n: int, *, method: str = "random", seed: int = 42, train: float = 0.8, val: float = 0.1,
             test: float = 0.1, digest: str = "", groups: Sequence[str] | None = None,
             group_kind: str = "", reason: str = "") -> SplitArtifact:
        """Split ``n`` rows by one of the four methods; ``groups`` is required by ``method="group"``."""
        spec = SplitSpec(method=method, train=train, val=val, test=test, seed=seed)
        indices = split_indices(n, spec, group_ids=groups)
        return cls(indices=indices, method=method, seed=seed, digest=digest, n=n,
                   groups=group_kind if groups is not None else "", reason=reason)

    @classmethod
    def by_regime(cls, labels: Sequence[str], *, hold_out: str | None = None, seed: int = 42, train: float = 0.8,
                  val: float = 0.1, digest: str = "", regime_name: str = "") -> SplitArtifact:
        """Split whole regime bands, never a band across two parts.

        With ``hold_out`` one band is the test set and everything else trains: that is the extrapolation split, and it
        is the only one that answers "does this model work in a regime it has not seen". Without it, the bands are
        dealt into train/val/test by the fractions, so a band is entirely in one part."""
        indices, parts = split_by_regime(labels, hold_out=hold_out, seed=seed, train=train, val=val)
        artifact = cls(indices=indices, method="regime" if hold_out is None else "extrapolation", seed=seed,
                       digest=digest, n=len(labels), reason=f"regimes of {regime_name or 'the spec'}",
                       regimes=parts)
        return artifact

    # ── use ───────────────────────────────────────────────────────────────────────────────────────────
    def check(self, n: int | None = None, digest: str | None = None) -> None:
        """Refuse an artifact that does not belong to this data (row count, or digest)."""
        if n is not None and int(n) != int(self.n):
            raise SplitError(f"the split was made for {self.n} rows and the data has {n}")
        if digest is not None and self.digest and digest != self.digest:
            raise SplitError(f"the split was made from dataset {self.digest[:12]}... and this is {digest[:12]}...; "
                             "indices into another dataset are not a split of this one")
        seen: set[int] = set()
        for part in PARTS:
            row_indices = np.asarray(self.indices[part]).tolist()
            rows = set(row_indices)
            overlap = rows & seen
            if overlap:
                raise SplitError(f"'{part}' shares {len(overlap)} rows with an earlier part, e.g. {sorted(overlap)[:5]}")
            if rows and (min(rows) < 0 or max(rows) >= self.n):
                raise SplitError(f"'{part}' has an index outside [0, {self.n})")
            if len(rows) != len(row_indices):
                raise SplitError(f"'{part}' has duplicate row indices")
            seen |= rows
        if len(seen) != self.n:
            raise SplitError(f"the split covers {len(seen)} of {self.n} rows: {self.n - len(seen)} would be dropped "
                             "silently")

    def mask(self, part: str, n: int | None = None) -> np.ndarray:
        """A boolean mask over the rows for ``part``, after checking it applies."""
        self.check(n=n)
        mask = np.zeros(self.n, dtype=bool)
        mask[np.asarray(self.indices[part], dtype=np.int64)] = True
        return mask

    def fit_normalization(self, arrays: Mapping[str, np.ndarray]) -> SplitArtifact:
        """Fit the normalizer on the **training rows only** and store it here, where the split lives."""
        train = np.asarray(self.indices["train"], dtype=np.int64)
        train_rows = {key: np.asarray(values)[train] for key, values in arrays.items()}
        self.normalization = Normalization().fit(train_rows)
        return self

    def apply_normalization(self, key: str, values: np.ndarray) -> np.ndarray:
        return self.normalization.apply(key, values)

    def group_overlap(self, groups: Sequence[str]) -> dict[str, list[str]]:
        """The groups that appear in more than one part -- leakage, as a list of the groups' names."""
        array = np.asarray(groups)
        seen: dict[str, list[str]] = {}
        for part in PARTS:
            for group in set(array[np.asarray(self.indices[part], dtype=np.int64)].tolist()):
                seen.setdefault(str(group), []).append(part)
        return {g: parts for g, parts in seen.items() if len(parts) > 1}

    # ── persistence ───────────────────────────────────────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.scheme,
            "method": self.method,
            "seed": int(self.seed),
            "n": int(self.n),
            "digest": self.digest,
            "groups": self.groups,
            "reason": self.reason,
            "created_at": self.created_at,
            "indices": {part: sorted(int(i) for i in np.asarray(self.indices[part])) for part in PARTS},
            "normalization": self.normalization.to_dict(),
            "regimes": {k: list(v) for k, v in self.regimes.items()},
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> SplitArtifact:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise SplitError(f"{path} is schema {data.get('schema')!r}, this library writes {SCHEMA!r}")
        return cls(indices={part: np.asarray(data["indices"][part], dtype=np.int64) for part in PARTS},
                   method=str(data["method"]), seed=int(data["seed"]), digest=str(data.get("digest", "")),
                   n=int(data.get("n", 0)), groups=str(data.get("groups", "")), reason=str(data.get("reason", "")),
                   scheme=data.get("schema", SCHEMA), created_at=str(data.get("created_at", "")),
                   normalization=Normalization.from_dict(data.get("normalization")),
                   regimes={k: list(v) for k, v in (data.get("regimes") or {}).items()})


# ── the splits that are not a shuffle ──────────────────────────────────────────────────────────────────────
def split_by_regime(labels: Sequence[str], *, hold_out: str | None = None, seed: int = 42, train: float = 0.8,
                    val: float = 0.1) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Split **whole bands**: a regime is never divided between two parts.

    ``hold_out`` names the band that becomes the test set and everything else trains (the extrapolation split). Without
    it the bands are dealt to train/val/test by the fractions -- and because a band is atomic, the achieved fractions
    are approximate, which the returned ``parts`` records."""
    array = np.asarray([str(label) for label in labels])
    if array.size == 0:
        return {part: np.zeros(0, dtype=np.int64) for part in PARTS}, {part: [] for part in PARTS}
    index = np.arange(array.size, dtype=np.int64)
    bands = sorted(set(array.tolist()))
    parts: dict[str, list[str]]

    if hold_out is not None:
        if hold_out not in bands:
            raise SplitError(f"hold_out {hold_out!r} is not one of the bands {bands}")
        parts = {"train": [b for b in bands if b != hold_out], "val": [], "test": [hold_out]}
    else:
        rng = np.random.default_rng(seed)
        shuffled = np.asarray(bands, dtype=object)
        rng.shuffle(shuffled)
        n_train, n_val, _ = _counts(len(bands), train, val)
        parts = {"train": [str(b) for b in shuffled[:n_train]],
                 "val": [str(b) for b in shuffled[n_train:n_train + n_val]],
                 "test": [str(b) for b in shuffled[n_train + n_val:]]}

    indices = {part: index[np.isin(array, parts[part])] for part in PARTS}
    return indices, parts


def extrapolation_split(labels: Sequence[str], hold_out: str, *, seed: int = 42,
                        digest: str = "") -> SplitArtifact:
    """The band ``hold_out`` is the test set and nothing else is: interpolation is what trains."""
    return SplitArtifact.by_regime(labels, hold_out=hold_out, seed=seed, digest=digest)


def apply_splits(splits: Any, n: int, *, ids: Sequence[str] | None = None) -> SplitArtifact:
    """Turn the ``Splits`` contract of :mod:`pinneapple_data.contracts` into an artifact, refusing overlap.

    The contract allowed explicit id lists and fractions, and nothing applied or read them -- two of the three
    failures that made ``Splits`` dead code. Explicit ids are resolved against ``ids`` (the row identifiers), and
    an id listed in two parts raises :class:`SplitError` instead of quietly training on the test set."""
    explicit = {part: getattr(splits, part, None) for part in PARTS}
    if any(isinstance(v, (list, tuple)) for v in explicit.values()):
        if ids is None:
            raise SplitError("the contract lists explicit ids; pass `ids` so they can be resolved to row numbers")
        position = {str(name): i for i, name in enumerate(ids)}
        indices: dict[str, np.ndarray] = {}
        seen: dict[int, str] = {}
        for part, value in explicit.items():
            if isinstance(value, (list, tuple)):
                rows = []
                for name in value:
                    if str(name) not in position:
                        raise SplitError(f"'{part}' names {name!r}, which is not among the {len(position)} row ids")
                    row = position[str(name)]
                    if row in seen:
                        raise SplitError(f"row {name!r} is in both '{seen[row]}' and '{part}': that is a leak, "
                                         "not a split")
                    seen[row] = part
                    rows.append(row)
                indices[part] = np.asarray(sorted(rows), dtype=np.int64)
            else:
                indices[part] = np.zeros(0, dtype=np.int64)
        return SplitArtifact(indices=indices, method="explicit", seed=int(splits.seed or 0), n=len(position),
                             reason="explicit id lists from the Splits contract")

    fractions = {part: float(getattr(splits, part) or 0.0) for part in PARTS}
    total = sum(fractions.values())
    if total <= 0:
        raise SplitError("the contract has neither explicit ids nor fractions")
    if total > 1 + 1e-9:
        raise SplitError(f"the fractions sum to {total}, which is more than one dataset")
    rest = 1.0 - total
    if rest > 1e-9:                                    # unassigned rows go to train, and the reason says so
        fractions["train"] += rest
    return SplitArtifact.make(n, method="random", seed=int(splits.seed or 42), train=fractions["train"],
                              val=fractions["val"], test=fractions["test"],
                              reason="fractions from the Splits contract; unassigned rows to train")


def check_no_leakage(artifact: SplitArtifact, groups: Sequence[str]) -> None:
    """Raise if any group spans two parts -- the check a group split exists for."""
    overlap = artifact.group_overlap(groups)
    if overlap:
        name, parts = next(iter(overlap.items()))
        raise SplitError(f"{len(overlap)} group(s) span more than one part, e.g. {name!r} in {parts}: a random split "
                         "of repeated bodies is how a held-out score becomes a training score")


# ── out-of-distribution evaluation ─────────────────────────────────────────────────────────────────────────
@dataclass
class DomainReport:
    """How far a part of the split reaches outside the range the training rows cover.

    A held-out score is only as good as the question it answers, and "the test rows are like the training rows"
    is a claim about the data that nothing checked. Holding out a band, a level or a geometry makes the test set
    *deliberately* unlike the training set; this report says by how much, per feature, before a model's number
    is read as an answer about that regime.
    """

    part: str
    features: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def outside(self) -> list[str]:
        """The features whose values in ``part`` leave the training range at all."""
        return sorted(name for name, info in self.features.items() if info["n_outside"])

    @property
    def in_domain(self) -> bool:
        """True when every row of ``part`` is inside the training range of every feature."""
        return not self.outside

    def worst(self) -> tuple[str, float] | None:
        """The feature with the largest relative excursion, and by how much (in training-range widths)."""
        if not self.features:
            return None
        name = max(self.features, key=lambda key: self.features[key]["excursion"])
        return name, float(self.features[name]["excursion"])

    def to_dict(self) -> dict[str, Any]:
        return {"part": self.part, "in_domain": self.in_domain, "outside": self.outside, "features": self.features}

    def describe(self) -> str:
        if self.in_domain:
            return f"{self.part}: every feature inside the training range"
        worst = self.worst()
        return (f"{self.part}: {len(self.outside)} feature(s) outside the training range "
                f"({', '.join(self.outside)}), largest excursion {worst[1]:.3g} training-range widths on {worst[0]!r}")


def operating_domain(artifact: SplitArtifact, features: Mapping[str, np.ndarray], *, part: str = "test",
                     margin: float = 0.0) -> DomainReport:
    """Measure how far ``part`` sits outside the training rows, feature by feature.

    ``margin`` widens the training range by that fraction of its own width on each side, for the case where the
    domain is declared wider than the samples that were run -- pass ``0.0`` to measure the samples themselves.

    ``excursion`` is the distance from the training range in units of that range's width, so features on
    different scales are comparable and ``>> 1`` reads immediately as extrapolation.
    """
    if part not in PARTS:
        raise SplitError(f"part must be one of {PARTS}; got {part!r}")
    artifact.check()
    train = np.asarray(artifact.indices["train"], dtype=np.int64)
    rows = np.asarray(artifact.indices[part], dtype=np.int64)
    report = DomainReport(part=part)
    for name, values in features.items():
        column = np.asarray(values, dtype=np.float64).reshape(-1)
        if column.size != artifact.n:
            raise SplitError(f"feature {name!r} has {column.size} values and the split covers {artifact.n} rows")
        low, high = float(column[train].min()), float(column[train].max())
        width = high - low
        pad = margin * width
        low, high = low - pad, high + pad
        sample = column[rows]
        if sample.size == 0:
            report.features[name] = {"train_min": low, "train_max": high, "part_min": None, "part_max": None,
                                     "n_outside": 0, "excursion": 0.0}
            continue
        below = np.maximum(low - sample, 0.0)
        above = np.maximum(sample - high, 0.0)
        outside = below + above
        scale = width if width > 0 else 1.0
        report.features[name] = {
            "train_min": low,
            "train_max": high,
            "part_min": float(sample.min()),
            "part_max": float(sample.max()),
            "n_outside": int(np.count_nonzero(outside > 0)),
            "excursion": float(outside.max() / scale),
        }
    return report
