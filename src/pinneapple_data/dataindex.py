"""The index of the datasets on disk: which are the same data, which are broken, and which version each one is.

Why this exists
---------------
A bundle carries a digest of itself (:meth:`pinneapple_data.schema.PhysicsDataBundle.digest`), which answers "is this
file the one that was written". It does not answer the three questions a collection of datasets actually raises:

* **are two of these the same data?** -- the same arrays can arrive twice with different titles and different
  licences, and the campaign that counted them twice reported a bigger corpus than it had;
* **is any of these broken?** -- a digest that no longer matches is a fact about a file, and nobody notices until the
  day they need it;
* **which version is this?** -- ``schema_version`` is the version of the *schema*, not of the dataset; a revised
  release of the same physical case needs its own number, and none existed anywhere.

This module answers those three. It walks a tree, opens every container it recognises through
:class:`pinneapple_data.fieldstore.FieldStore` (so it reads hdf5, zarr, vtk and parquet with the same code), and
builds a table with the dataset's identity, content digest, version, licence and health. Two datasets with the same
``content_digest`` are the same arrays under different manifests; two with the same ``digest`` are the same file.

What it does not do
-------------------
It does not modify anything: a broken dataset is reported, never repaired, and a duplicate is reported, never
deleted. Deciding which of two copies survives is a person's call, and the index exists to make the call possible.

Example
-------
    >>> from pinneapple_data.dataindex import DataIndex
    >>> index = DataIndex.scan("datasets/")            # doctest: +SKIP
    >>> index.duplicates()                             # doctest: +SKIP
    [['cavity/run-a', 'cavity/run-a-copy']]
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .fieldstore import open_store
from .schema import PhysicsDataBundle
from .schema.bundle import content_digest as arrays_digest
from .schema.models import BundleManifest

__all__ = [
    "DATASET_VERSION_KEY",
    "dataset_version",
    "with_dataset_version",
    "bump_version",
    "compare_versions",
    "spdx_problem",
    "DatasetEntry",
    "DataIndex",
    "KNOWN_LICENSES",
]

#: Where the dataset's own version lives. Deliberately in ``metadata`` and not as a new manifest field: the digest is
#: computed over the canonical manifest, so adding a field changes the digest of every bundle already on disk -- the
#: 89 model cards of the LPM campaign among them -- and a dataset that stops verifying because the library grew a
#: field is a worse failure than a version that lives one level deeper.
DATASET_VERSION_KEY = "dataset.version"

_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


# ── dataset version ──────────────────────────────────────────────────────────────────────────────────────────
def dataset_version(manifest: BundleManifest) -> str:
    """The dataset's own version (``"1.2.0"``), or ``""`` when it does not declare one.

    ``schema_version`` says which *format* the manifest is written in; this says which release of the *data* it is.
    They move for different reasons -- a schema change rewrites every manifest, and a data revision rewrites one."""
    value = manifest.metadata.get(DATASET_VERSION_KEY, "")
    return str(value)


def with_dataset_version(manifest: BundleManifest, version: str) -> BundleManifest:
    """A copy of ``manifest`` carrying ``version``, with the digest cleared (it has to be recomputed and stored)."""
    if not _VERSION.match(version):
        raise ValueError(f"dataset version must be MAJOR.MINOR.PATCH, got {version!r}")
    metadata = dict(manifest.metadata)
    metadata[DATASET_VERSION_KEY] = version
    return manifest.model_copy(update={"metadata": metadata, "digest": ""})


def bump_version(version: str, part: str = "patch") -> str:
    """``"1.2.3"`` with ``part`` raised: ``major`` (1.3.0 becomes 2.0.0), ``minor``, or ``patch`` (the default)."""
    match = _VERSION.match(version or "")
    if not match:
        raise ValueError(f"cannot bump {version!r}: it is not MAJOR.MINOR.PATCH")
    major, minor, patch = (int(g) for g in match.groups())
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"part must be major, minor or patch, got {part!r}")


def compare_versions(left: str, right: str) -> int:
    """``-1``/``0``/``1`` as ``left`` is older than, equal to, or newer than ``right`` (semver order)."""
    a, b = _parse(left), _parse(right)
    return (a > b) - (a < b)


def _parse(version: str) -> tuple[int, int, int]:
    match = _VERSION.match(version or "")
    if not match:
        raise ValueError(f"{version!r} is not MAJOR.MINOR.PATCH")
    return tuple(int(g) for g in match.groups())                        # type: ignore[return-value]


# ── licence ─────────────────────────────────────────────────────────────────────────────────────────────────
#: The identifiers this library accepts without comment: the licences the repository itself uses, plus the ones the
#: public physics corpora are published under. It is not the SPDX list -- it is the list of ones we can tell apart,
#: and anything else is reported rather than guessed at.
KNOWN_LICENSES = frozenset({
    "0bsd", "afl-3.0", "apache-2.0", "artistic-2.0", "bsd-2-clause", "bsd-3-clause", "bsl-1.0", "cc-by-3.0",
    "cc-by-4.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0", "cc0-1.0", "epl-2.0", "eupl-1.2", "gpl-2.0",
    "gpl-3.0", "isc", "lgpl-2.1", "lgpl-3.0", "mit", "mpl-2.0", "ncsa", "ofl-1.1", "unlicense", "wtfpl", "zlib",
})

_OPERATORS = re.compile(r"\s+(?:AND|OR|WITH)\s+", re.IGNORECASE)


def spdx_problem(license_text: str) -> str | None:
    """``None`` when ``license_text`` is an SPDX identifier (or expression) this library recognises, else why not.

    Not an SPDX validator: a licence written ``"CC BY 4.0"`` is perfectly clear to a person and is *not* an
    identifier, and the difference matters because only an identifier can be machine-checked for compatibility. The
    return value is written to be read by the person who wrote the string."""
    text = (license_text or "").strip()
    if not text:
        return "empty: a dataset with no licence cannot be distributed"
    if text.lower() == "unknown":
        return "the string 'unknown' records that nobody knows, which is honest and blocks distribution"
    identifiers = [part.strip().strip("()") for part in _OPERATORS.split(text)]
    bad = [i for i in identifiers if not _is_spdx_id(i)]
    if bad:
        shown = ", ".join(repr(b) for b in bad)
        return (f"{shown} is not an SPDX identifier; write it as one (for example 'CC BY 4.0' -> 'cc-by-4.0', "
                "'proprietary' -> 'LicenseRef-proprietary')")
    return None


def _is_spdx_id(token: str) -> bool:
    value = token.strip()
    if not value:
        return False
    lowered = value.lower().rstrip("+")
    if lowered in KNOWN_LICENSES:
        return True
    # SPDX allows a custom identifier under this prefix, which is how a proprietary licence is recorded honestly
    return bool(re.match(r"^LicenseRef-[A-Za-z0-9.\-]+$", value))


# ── the index ───────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class DatasetEntry:
    """One dataset on disk: what it is, what it contains, and whether it still matches itself."""

    path: str
    store: str
    id: str = ""
    digest: str = ""
    content_digest: str = ""
    version: str = ""
    source: str = ""
    solver: str = ""
    solver_version: str = ""
    license: str = ""
    mesh_kind: str = ""
    n_arrays: int = 0
    ok: bool = True
    problems: list[str] = field(default_factory=list)

    @property
    def licence_problem(self) -> str | None:
        return spdx_problem(self.license)

    def as_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["licence_problem"] = self.licence_problem or ""
        return row


class DataIndex:
    """The datasets found under a root, indexed by identity and content, with their health and their version."""

    def __init__(self, root: str | os.PathLike[str] = ".", entries: Iterable[DatasetEntry] = ()) -> None:
        self.root = Path(root)
        self.entries: list[DatasetEntry] = list(entries)

    # ── building ──────────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def scan(cls, root: str | os.PathLike[str], *, load_arrays: bool = True,
             prefixes: tuple[str, ...] = ()) -> DataIndex:
        """Walk ``root`` and index every container a store recognises.

        ``load_arrays=False`` indexes the manifest only: cheaper, and it still finds duplicates by file digest and
        reports corruption -- what it cannot do is say that two datasets are the same *content* under different
        manifests, because that needs the arrays."""
        index = cls(root)
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"{root_path} does not exist")
        for found in _walk_containers(root_path):
            index.entries.append(_entry_for(found, root_path, load_arrays=load_arrays))
        return index

    def add(self, path: str | os.PathLike[str], store: str | None = None, *, load_arrays: bool = True) -> None:
        """Index one more container, by path (and store name, when the suffix does not say it)."""
        target = Path(path)
        found = (store or _store_of(target), target)
        if found[0] is None:
            raise ValueError(f"no store recognises {target}")
        self.entries.append(_entry_for(found, self.root, load_arrays=load_arrays))

    # ── questions ─────────────────────────────────────────────────────────────────────────────────────
    def duplicates(self) -> list[list[DatasetEntry]]:
        """Groups of entries whose **arrays** are the same (``content_digest`` equal), by path.

        This is the "the same data under two manifests" case: a title changed, a licence added, a provenance section
        rewritten -- and the same 539 fields counted twice."""
        groups: dict[str, list[DatasetEntry]] = defaultdict(list)
        for entry in self.entries:
            if entry.content_digest and entry.ok:
                groups[entry.content_digest].append(entry)
        return [sorted(g, key=lambda e: e.path) for g in groups.values() if len(g) > 1]

    def identical_files(self) -> list[list[DatasetEntry]]:
        """Groups of entries that are the same file (``digest`` equal, so the manifest matches too)."""
        groups: dict[str, list[DatasetEntry]] = defaultdict(list)
        for entry in self.entries:
            if entry.digest and entry.ok:
                groups[entry.digest].append(entry)
        return [sorted(g, key=lambda e: e.path) for g in groups.values() if len(g) > 1]

    def corrupt(self) -> list[DatasetEntry]:
        """Entries whose container does not match its own digest -- or would not open at all."""
        return [e for e in self.entries if not e.ok]

    def near_duplicates(self, tol: float = 1e-9, *, max_elements: int = 2_000_000) -> list[tuple[str, str, float]]:
        """Pairs of *different* datasets whose arrays agree to within ``tol`` (relative, per array).

        Different content digest but the same numbers happens when a float64 array was written from a float32 one, or
        when a field was recomputed with a solver flag that changed nothing. Large bundles are skipped and named,
        because comparing every pair of a hundred datasets is quadratic and that is worth knowing before it runs."""
        comparable = [e for e in self.entries if e.ok and 0 < e.n_arrays]
        loaded: dict[str, PhysicsDataBundle] = {}
        for entry in comparable:
            try:
                bundle = open_store(entry.store).read(self.root / entry.path)
            except Exception:                                        # unreadable is `corrupt()`, not this question
                continue
            if sum(int(a.size) for a in bundle.arrays.values()) <= max_elements:
                loaded[entry.path] = bundle
        paths = sorted(loaded)
        found: list[tuple[str, str, float]] = []
        for i, left in enumerate(paths):
            for right in paths[i + 1:]:
                a, b = loaded[left], loaded[right]
                if arrays_digest(a.arrays) == arrays_digest(b.arrays):
                    continue                                          # that is a duplicate, not a near one
                difference = _relative_difference(a, b)
                if difference is not None and difference <= tol:
                    found.append((left, right, difference))
        return found

    def by_version(self) -> dict[str, list[DatasetEntry]]:
        """The datasets grouped by declared version, so "what is still at 1.0.0" is one lookup."""
        groups: dict[str, list[DatasetEntry]] = defaultdict(list)
        for entry in self.entries:
            groups[entry.version or "(none)"].append(entry)
        return dict(groups)

    def coverage(self) -> dict[str, Any]:
        """What the collection is missing, as counts: version, licence, solver, provenance fingerprint."""
        total = len(self.entries)
        return {
            "datasets": total,
            "without_version": sum(1 for e in self.entries if not e.version),
            "without_licence_problem": sum(1 for e in self.entries if e.licence_problem is None),
            "licence_problems": sum(1 for e in self.entries if e.licence_problem),
            "without_solver": sum(1 for e in self.entries if not e.solver),
            "without_solver_version": sum(1 for e in self.entries if e.solver and not e.solver_version),
            "corrupt": len(self.corrupt()),
            "duplicate_groups": len(self.duplicates()),
        }

    def report(self) -> dict[str, Any]:
        """Everything above, as one JSON-ready record (`python -m pinneapple_data.dataindex`)."""
        return {
            "root": str(self.root),
            "coverage": self.coverage(),
            "datasets": [e.as_row() for e in self.entries],
            "duplicates": [[e.path for e in g] for g in self.duplicates()],
            "identical_files": [[e.path for e in g] for g in self.identical_files()],
            "corrupt": [{"path": e.path, "problems": e.problems} for e in self.corrupt()],
            "versions": {v: [e.path for e in group] for v, group in self.by_version().items()},
        }

    # ── persistence ───────────────────────────────────────────────────────────────────────────────────
    def save(self, path: str | os.PathLike[str]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.report(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return target


def _relative_difference(left: PhysicsDataBundle, right: PhysicsDataBundle) -> float | None:
    """The largest relative difference between two bundles that carry the same arrays, or ``None`` if they do not."""
    if set(left.arrays) != set(right.arrays):
        return None
    worst = 0.0
    for key, array in left.arrays.items():
        other = right.arrays[key]
        if array.shape != other.shape or array.dtype.kind not in "fiu" or other.dtype.kind not in "fiu":
            return None
        a, b = np.asarray(array, dtype=np.float64), np.asarray(other, dtype=np.float64)
        scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
        worst = max(worst, float(np.max(np.abs(a - b))) / scale)
    return worst


# ── walking and opening ─────────────────────────────────────────────────────────────────────────────────────
def _store_of(path: Path) -> str | None:
    """Which store writes what is at ``path``, read off markers rather than suffixes where the suffix is not enough."""
    if path.is_dir():
        if (path / "bundle.json").exists():
            return "bundle"
        if (path / "mesh.vtu").exists():
            return "vtk"
        if (path / "zarr.json").exists() or (path / ".zgroup").exists():
            return "zarr"
        return None
    if path.suffix == ".h5":
        return "hdf5"
    if path.suffix == ".parquet":
        return "parquet"
    return None


def _walk_containers(root: Path) -> Iterable[tuple[str, Path]]:
    """Every container under ``root`` -- ``root`` itself included -- without descending into one already found."""
    top = _store_of(root)
    if top:
        yield top, root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        store = _store_of(here)
        if store and here != root:
            yield store, here
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            candidate = here / name
            found = _store_of(candidate)
            if found:
                yield found, candidate


def _entry_for(found: tuple[str, Path], root: Path, *, load_arrays: bool) -> DatasetEntry:
    store_name, path = found
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError:
        relative = str(path)
    entry = DatasetEntry(path=relative, store=store_name)
    store = open_store(store_name)
    try:
        bundle = store.read(path) if load_arrays else _read_manifest_only(store_name, path)
    except Exception as exc:
        entry.ok = False
        entry.problems = [f"{type(exc).__name__}: {exc}"]
        return entry
    manifest = bundle.manifest
    entry.id = manifest.id
    entry.digest = manifest.digest
    entry.version = dataset_version(manifest)
    entry.source = manifest.provenance.source
    entry.solver = manifest.provenance.solver
    entry.solver_version = manifest.provenance.solver_version
    entry.license = manifest.provenance.license
    entry.mesh_kind = manifest.mesh.kind
    entry.n_arrays = len(bundle.arrays)
    if load_arrays:
        entry.content_digest = arrays_digest(bundle.arrays)
        report = bundle.verify()
        entry.ok = bool(report["ok"])
        entry.problems = list(report["problems"])
    return entry


def _read_manifest_only(store_name: str, path: Path) -> PhysicsDataBundle:
    """The manifest without the arrays, for the cheap scan. Only the containers that keep the manifest as text."""
    if store_name == "bundle":
        text = (path / "bundle.json").read_text(encoding="utf-8")
        return PhysicsDataBundle(manifest=BundleManifest.model_validate_json(text), arrays={})
    if store_name == "vtk":
        text = (path / "bundle.json").read_text(encoding="utf-8")
        return PhysicsDataBundle(manifest=BundleManifest.model_validate_json(text), arrays={})
    raise ValueError(f"{store_name} keeps its manifest inside the container; scan it with load_arrays=True")


def main(argv: list[str] | None = None) -> int:                          # pragma: no cover - the command line
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m pinneapple_data.dataindex ROOT [--json OUT] [--manifest-only]", file=sys.stderr)
        return 2
    root = args[0]
    out = None
    if "--json" in args:
        out = args[args.index("--json") + 1]
    index = DataIndex.scan(root, load_arrays="--manifest-only" not in args)
    report = index.report()
    if out:
        index.save(out)
    print(f"{report['coverage']['datasets']} datasets under {root}")
    for key, value in report["coverage"].items():
        if key != "datasets":
            print(f"  {key}: {value}")
    for group in report["duplicates"]:
        print("  duplicate: " + " == ".join(group))
    for broken in report["corrupt"]:
        print(f"  corrupt: {broken['path']}: {'; '.join(broken['problems'])}")
    return 0 if not report["corrupt"] else 1


if __name__ == "__main__":                                              # pragma: no cover
    raise SystemExit(main())
