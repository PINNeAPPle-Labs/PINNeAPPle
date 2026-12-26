"""The versioned manifest of the dataset factory: what went in, what came out, and the hash of both.

Every artefact the factory touches is written down here with its SHA-256 and size, in one document that is the
answer to "is this dataset the one I built": :meth:`Manifest.verify` re-hashes every file it names and reports what
is missing and what changed. The schema is versioned (:data:`MANIFEST_SCHEMA`) and a manifest of another version is
refused rather than read with guessed meaning.

    from pinneapple_data.factory import Manifest

    m = Manifest(factory="laminar-pipe", root="runs/pipe")
    m.add_path("runs/pipe/designs.csv", kind="output", note="the sampled designs")
    m.write()
    m.verify()                     # [] when every file still hashes to what was recorded
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: version of the manifest document; a change of meaning bumps it
MANIFEST_SCHEMA = "pinneapple.dataset_factory/1"

#: the name the manifest is written under inside its root
MANIFEST_FILE = "manifest.json"

#: what a recorded path is: an input the run read, an output it wrote, or a reference it was built against
KINDS = ("input", "output", "reference")


class ManifestError(ValueError):
    """The manifest is malformed, of another version, or names something it cannot vouch for."""


def sha256_of(path: str | Path) -> str:
    """The SHA-256 of a file, read in blocks so a 4 GB solver output does not become 4 GB of memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Entry:
    """One file the manifest vouches for: where it is, how big, and the hash that says it is still the same one."""

    path: str                                  # relative to the manifest's root
    sha256: str
    bytes: int = 0
    kind: str = "output"
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ManifestError(f"entry kind {self.kind!r} is not one of {KINDS}")
        if not isinstance(self.sha256, str):
            raise ManifestError(f"{self.path}: a SHA-256 must be a string of 64 ASCII hex characters")
        if len(self.sha256) != 64:
            raise ManifestError(f"{self.path}: a SHA-256 is 64 hex characters, got {len(self.sha256)}")
        if any(c not in "0123456789abcdefABCDEF" for c in self.sha256):
            raise ManifestError(f"{self.path}: a SHA-256 must contain only ASCII hex characters")

    def verify(self, root: Path) -> list[str]:
        """Every way this entry no longer matches the file it names (empty when it does)."""
        p = Path(root) / self.path
        if not p.is_file():
            return [f"{self.path}: missing"]
        problems = []
        if p.stat().st_size != self.bytes:
            problems.append(f"{self.path}: {p.stat().st_size} bytes, recorded {self.bytes}")
        if sha256_of(p) != self.sha256:
            problems.append(f"{self.path}: the SHA-256 changed since the manifest was written")
        return problems


@dataclass
class Manifest:
    """The record of one factory run: its inputs, its outputs, and the declaration that produced them."""

    factory: str
    root: str | Path = "."
    schema: str = MANIFEST_SCHEMA
    created: str = ""
    entries: list[Entry] = field(default_factory=list)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    designs: list[dict[str, Any]] = field(default_factory=list)
    solvers: Mapping[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    parent: str = ""                            # the digest of the manifest this one was built from

    def __post_init__(self) -> None:
        if self.schema != MANIFEST_SCHEMA:
            raise ManifestError(f"manifest schema {self.schema!r} is not {MANIFEST_SCHEMA!r}")
        if not self.factory:
            raise ManifestError("a manifest names the factory that produced it")
        self.root = Path(self.root)

    # -- what it vouches for ---------------------------------------------------------------------------------------
    def add_path(self, path: str | Path, *, kind: str = "output", note: str = "") -> Entry:
        """Record a file by its path (relative paths are resolved against the root) and its SHA-256."""
        p = Path(path)
        full = p if p.is_absolute() else Path(self.root) / p
        if not full.is_file():
            raise ManifestError(f"cannot record {full}: it is not a file")
        relative = _relative(full, Path(self.root))
        entry = Entry(relative, sha256_of(full), full.stat().st_size, kind, note)
        self.entries = [e for e in self.entries if e.path != relative] + [entry]
        return entry

    def add_entries(self, entries: Iterable[Entry]) -> None:
        self.entries = [*self.entries, *entries]

    def entry(self, path: str) -> Entry | None:
        return next((e for e in self.entries if e.path == path), None)

    def verify(self) -> list[str]:
        """Every way the tree disagrees with the manifest: a missing file, a changed hash, a size that moved."""
        problems: list[str] = []
        for entry in self.entries:
            problems += entry.verify(Path(self.root))
        return problems

    # -- the wire form ---------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "factory": self.factory,
            "created": self.created,
            "entries": [{"path": e.path, "sha256": e.sha256, "bytes": e.bytes, "kind": e.kind, "note": e.note}
                        for e in sorted(self.entries, key=lambda e: e.path)],
            "parameters": dict(self.parameters),
            "designs": list(self.designs),
            "solvers": dict(self.solvers),
            "notes": list(self.notes),
            "parent": self.parent,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, root: str | Path = ".") -> Manifest:
        d = dict(data)
        d["schema"] = d.get("schema", "")
        d["root"] = root
        d["entries"] = [Entry(**e) for e in d.get("entries") or ()]
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def digest(self) -> str:
        """A hash of the whole record: two factories that produced the same tree produce the same digest."""
        body = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(body.encode()).hexdigest()

    def _path(self) -> Path:
        return Path(self.root) / MANIFEST_FILE

    def write(self, path: str | Path | None = None) -> Path:
        """Write the manifest (``<root>/manifest.json`` by default), JSON-sorted so a diff is readable."""
        p = Path(path) if path is not None else self._path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
        return p

    @classmethod
    def read(cls, path: str | Path) -> Manifest:
        """Read a manifest, refusing a version it does not know."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("schema") != MANIFEST_SCHEMA:
            raise ManifestError(f"{p}: schema {data.get('schema')!r} is not {MANIFEST_SCHEMA!r}")
        return cls.from_dict(data, root=p.parent)


def _relative(full: Path, root: Path) -> str:
    """The path as the manifest stores it: relative to the root when it is under it, absolute when it is not."""
    try:
        return full.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return full.resolve().as_posix()


__all__ = ["MANIFEST_SCHEMA", "MANIFEST_FILE", "KINDS", "ManifestError", "sha256_of", "Entry", "Manifest"]
