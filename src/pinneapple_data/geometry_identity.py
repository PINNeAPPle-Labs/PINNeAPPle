"""Which geometry each sample belongs to, when the samples do not share one.

A bundle carries **one** mesh and **one** geometry, which is right for a parametric study on a fixed shape and
wrong for the case that dominates real work: a dataset of hundreds of simulations, each on its own CAD. In
that dataset the geometry is not a property of the dataset, it is a property of the *sample*, and losing it
has two costs. A split that ignores it puts the same shape on both sides and measures memorisation
(``pinneapple_data.leakage`` exists for exactly that). And a surrogate trained on it cannot say which
geometry it is interpolating between and which it is extrapolating to.

:class:`GeometryIdentity` is the fingerprint of one shape — a digest of its coordinates, so two files that
describe the same shape agree and two shapes that differ by a millimetre do not. :class:`VariableMeshDataset`
is the per-sample association, and it refuses the three ways the association goes wrong: a sample with no
identity, two samples whose names disagree with their digests, and a "variable" dataset that turns out to
have one geometry.

    >>> from pinneapple_data.geometry_identity import GeometryIdentity, VariableMeshDataset
    >>> a = GeometryIdentity.from_points([[0, 0], [1, 0], [1, 1]], name="plate_a")
    >>> b = GeometryIdentity.from_points([[0, 0], [2, 0], [2, 2]], name="plate_b")
    >>> data = VariableMeshDataset((a, a, b), fields=("u", "v"))
    >>> data.geometry_ids()
    ('plate_a', 'plate_a', 'plate_b')
    >>> data.groups()
    {'plate_a': [0, 1], 'plate_b': [2]}

``geometry_ids()`` is the split key: it is the ``by=`` argument ``leakage.split`` wants, so the two modules
compose without either knowing about the other.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: The kinds of thing an identity can name.
KINDS: tuple[str, ...] = ("mesh", "cad", "parametric", "analytic")

#: Decimals kept when digesting coordinates: a micrometre at the scale of a metre, below what any of these
#: cases resolves, so a CAD export and its re-export agree.
ROUND = 9


def _digest(points: Any) -> str:
    """A digest of the coordinates, rounded so that two files of the same shape agree.

    The rounding is the point: a CAD export and a re-export differ in the last bits of a coordinate, and a
    digest that changed with them would report one shape as two. ``ROUND`` decimals is a micrometre at the
    scale of a metre, which is below what any of these cases resolves.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.size == 0:
        raise ValueError("a geometry identity needs coordinates; an empty shape has no identity")
    rounded = np.round(array.reshape(len(array), -1), ROUND)
    return hashlib.sha256(np.ascontiguousarray(rounded).tobytes()).hexdigest()


@dataclass(frozen=True)
class GeometryIdentity:
    """One shape, named and fingerprinted."""

    name: str
    digest: str
    kind: str = "mesh"
    dimension: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a geometry identity needs a name: an unnamed shape cannot be cited in a split")
        if not self.digest:
            raise ValueError(f"geometry {self.name!r} has no digest, so two shapes cannot be told apart")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}; got {self.kind!r}")

    @classmethod
    def from_points(cls, points: Any, *, name: str, kind: str = "mesh") -> GeometryIdentity:
        """The identity of a shape given its node coordinates."""
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"points must be (n_nodes, n_dim); got shape {array.shape}")
        return cls(name=name, digest=_digest(array), kind=kind, dimension=int(array.shape[1]))

    @classmethod
    def of(cls, geometry: Any, *, name: str | None = None) -> GeometryIdentity:
        """The identity of an object that carries coordinates — a ``Mesh``, a ``MeshData`` or a geometry."""
        for attribute in ("points", "vertices"):
            points = getattr(geometry, attribute, None)
            if points is not None:
                return cls.from_points(points, name=name or getattr(geometry, "name", "") or "geometry")
        raise TypeError(
            f"{type(geometry).__name__} carries no points or vertices, so it has no coordinates to digest"
        )

    def describe(self) -> str:
        return f"{self.name} ({self.kind}, {self.dimension}-D, {self.digest[:12]})"


@dataclass(frozen=True)
class VariableMeshDataset:
    """One geometry identity per sample, for a dataset whose samples do not share a shape."""

    identities: tuple[GeometryIdentity, ...]
    fields: tuple[str, ...] = field(default=())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.identities:
            raise ValueError("a dataset with no sample has no geometry to associate")

    def __len__(self) -> int:
        return len(self.identities)

    def geometry_ids(self) -> tuple[str, ...]:
        """The split key: one name per sample, in sample order."""
        return tuple(identity.name for identity in self.identities)

    def digests(self) -> tuple[str, ...]:
        return tuple(identity.digest for identity in self.identities)

    def groups(self) -> dict[str, list[int]]:
        """Sample indices grouped by geometry — what a whole-group split needs."""
        grouped: dict[str, list[int]] = {}
        for index, identity in enumerate(self.identities):
            grouped.setdefault(identity.name, []).append(index)
        return grouped

    def subset(self, indices: Iterable[int]) -> VariableMeshDataset:
        """The same dataset restricted to some samples, keeping their identities."""
        picked = tuple(self.identities[index] for index in indices)
        return VariableMeshDataset(picked, self.fields, dict(self.metadata))

    def check(self) -> list[str]:
        """Everything wrong with the association, as sentences. Empty is the only acceptable answer."""
        problems: list[str] = []
        by_name: dict[str, set[str]] = {}
        by_digest: dict[str, set[str]] = {}
        for index, identity in enumerate(self.identities):
            if not identity.name:
                problems.append(f"sample {index} has no geometry name")
                continue
            by_name.setdefault(identity.name, set()).add(identity.digest)
            by_digest.setdefault(identity.digest, set()).add(identity.name)

        for name, digests in by_name.items():
            if len(digests) > 1:
                problems.append(
                    f"geometry {name!r} is associated with {len(digests)} different shapes; one name must "
                    "mean one shape, or a split by name puts the same shape on both sides"
                )
        for digest, names in by_digest.items():
            if len(names) > 1:
                problems.append(
                    f"one shape ({digest[:12]}) is filed under {len(names)} names ({', '.join(sorted(names))}); "
                    "a split by name would treat it as different shapes"
                )
        return problems

    @property
    def variable(self) -> bool:
        """Whether the samples really do have more than one geometry."""
        return len(set(self.digests())) > 1

    def describe(self) -> str:
        return (
            f"{len(self)} sample(s) over {len(self.groups())} geometry(ies)"
            + ("" if self.variable else ", all the same shape")
        )
